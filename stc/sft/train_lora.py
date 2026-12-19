"""Step 1.6: LoRA SFT of Qwen3-VL-2B (or another backend, STC_MODEL) on the step 1.5 examples (proposal §11 step 1.6).

LoRA on the language model's attention + MLP projections, plus full training of the vision-language merger;
vision encoder frozen. Loss on the assistant tokens only. Batch 1 with gradient accumulation, bf16, gradient
checkpointing. Saves <out>/last every --save-every optimizer steps (adapter + merger + optimizer + position) and
resumes from it automatically, so a Colab disconnect costs at most --save-every steps. The final adapter goes to
<out>/adapter (load with stc.model.runner.Runner(adapter=...)).

  python -m stc.sft.train_lora --train $DATA_ROOT/sft/train.jsonl --val $DATA_ROOT/sft/val.jsonl --out checkpoints/sft_v1
  ... --max-steps 10 --save-every 5 --eval-every 5 --eval-n 4        # smoke test
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import paths as cfg  # noqa: E402

from stc.model import backends  # noqa: E402
from stc.model.runner import EXTRA, MODEL  # noqa: E402

# Per-model LoRA targets and trained projector: stc/model/backends.py (Qwen3-VL: language-model attention + MLP
# projections, and the vision-language merger, as in step 1.6).


class Encoder:
    """Example -> input tensors with labels masked to the assistant reply."""

    def __init__(self, proc, sp):
        self.proc, self.sp = proc, sp

    def __call__(self, ex):
        from PIL import Image
        prompt = backends.chat_text(self.proc, self.sp, ex["content"])
        full = backends.chat_text(self.proc, self.sp, ex["content"], target=ex["target"])
        images = [Image.open(os.path.join(cfg.DATA, p)).convert("RGB") for p in ex["images"]]
        enc = backends.inputs(self.proc, self.sp, ex["content"], images, text=full)
        ids = enc["input_ids"][0]
        n_prompt = None
        if full.startswith(prompt):                     # cheap path: tokenize only the reply and check the tail
            tail = self.proc.tokenizer(full[len(prompt):], add_special_tokens=False)["input_ids"]
            if ids[-len(tail):].tolist() == tail:
                n_prompt = len(ids) - len(tail)
        if n_prompt is None:                            # fallback: encode the prompt with the same images
            n_prompt = backends.inputs(self.proc, self.sp, ex["content"], images, text=prompt)["input_ids"].shape[1]
        labels = ids.clone()
        labels[:n_prompt] = -100
        enc["labels"] = labels[None]
        return dict(enc)


def lr_at(step, total, base, warmup_frac=0.03, floor=0.1):
    warm = max(1, int(total * warmup_frac))
    if step < warm:
        return base * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--accum", type=int, default=16, help="examples per optimizer step (batch 1)")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many optimizer steps")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--no-merger", action="store_true", help="freeze the vision-language merger")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.manual_seed(a.seed)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev != "cuda" or torch.cuda.is_bf16_supported() else torch.float16
    train = [json.loads(l) for l in open(a.train)]
    val = [json.loads(l) for l in open(a.val)][: a.eval_n] if a.val else []
    os.makedirs(a.out, exist_ok=True)
    last = os.path.join(a.out, "last")

    sp = backends.spec(a.model)
    LORA_TARGETS = sp["lora"]

    def is_merger(name):
        return backends.is_projector(sp, name)

    proc = AutoProcessor.from_pretrained(sp["id"], **backends.proc_kwargs(sp))
    model = AutoModelForImageTextToText.from_pretrained(sp["id"], dtype=dtype, device_map=dev,
                                                        **backends.load_kwargs(sp))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if sp["id"] != "allenai/Molmo2-4B":                  # Molmo2: see below
        model.enable_input_require_grads()
    state = {"opt_step": 0, "micro": 0}
    if os.path.exists(os.path.join(last, "state.json")):
        model = PeftModel.from_pretrained(model, last, is_trainable=True)
        state = json.load(open(os.path.join(last, "state.json")))
        print(f"resuming from {last} at optimizer step {state['opt_step']}")
    else:
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout,
                                                 target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    if sp["id"] == "allenai/Molmo2-4B":
        # Molmo2 adds image features into the token embeddings in place, which fails once the embedding output is
        # made to require grad (PEFT's wrapper does that; the call above is skipped). Non-reentrant checkpointing does not
        # need it, and the trained projector already carries gradients into the language model.
        model.base_model.model.disable_input_require_grads()
    n_lora = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A"))
    if n_lora == 0:
        raise SystemExit(f"LoRA matched no modules with {LORA_TARGETS}")
    merger = [p for n, p in model.named_parameters() if is_merger(n)]
    if not a.no_merger:
        if not merger:
            raise SystemExit(f"no vision-language projector parameters found (names containing {sp['proj']})")
        for p in merger:
            p.requires_grad = True
    if os.path.exists(os.path.join(last, EXTRA)):
        model.load_state_dict(torch.load(os.path.join(last, EXTRA), map_location=dev), strict=False)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"LoRA modules {n_lora}; trainable params {sum(p.numel() for p in params) / 1e6:.1f}M "
          f"(merger {'trained' if not a.no_merger else 'frozen'}: {sum(p.numel() for p in merger) / 1e6:.1f}M)")

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    if os.path.exists(os.path.join(last, "optimizer.pt")):
        opt.load_state_dict(torch.load(os.path.join(last, "optimizer.pt"), map_location=dev))
    n_micro_total = int(len(train) * a.epochs)
    total = math.ceil(n_micro_total / a.accum) if a.max_steps is None else min(a.max_steps, math.ceil(n_micro_total / a.accum))

    enc = Encoder(proc, sp)

    def to_dev(b):
        if sp["mode"] == "interleaved":                  # Qwen3-VL: as in step 1.6
            return {k: v.to(dev) for k, v in b.items()}
        return {k: v.to(dev, dtype) if v.is_floating_point() else v.to(dev) for k, v in b.items()}

    class DS(Dataset):
        def __init__(self, order):
            self.order = order

        def __len__(self):
            return len(self.order)

        def __getitem__(self, i):
            return enc(train[self.order[i]])

    order = []                                            # one fixed example order over all epochs
    for e in range(math.ceil(a.epochs)):
        order += np.random.default_rng(a.seed + e).permutation(len(train)).tolist()
    order = order[: total * a.accum][state["micro"]:]     # skip what was already trained on
    loader = DataLoader(DS(order), batch_size=None, shuffle=False, num_workers=a.workers,
                        persistent_workers=a.workers > 0)
    log_f = open(os.path.join(a.out, "train_log.jsonl"), "a")

    def save(path):
        model.save_pretrained(path)
        torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if is_merger(n) and p.requires_grad},
                   os.path.join(path, EXTRA))
        torch.save(opt.state_dict(), os.path.join(path, "optimizer.pt"))
        json.dump({**state, "args": vars(a)}, open(os.path.join(path, "state.json"), "w"), indent=1)

    @torch.no_grad()
    def val_loss():
        model.eval()
        ls = [model(**to_dev(enc(ex))).loss.item() for ex in val]
        model.train()
        return float(np.mean(ls)) if ls else float("nan")

    model.train()
    t0, toks, run_loss, k = time.time(), 0, [], 0
    for batch in loader:
        if state["opt_step"] >= total:
            break
        batch = to_dev(batch)
        loss = model(**batch).loss / a.accum
        loss.backward()
        run_loss.append(loss.item() * a.accum)
        toks += int(batch["input_ids"].shape[1])
        state["micro"] += 1
        k += 1
        if k % a.accum:
            continue
        for g in opt.param_groups:
            g["lr"] = lr_at(state["opt_step"], total, a.lr)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        state["opt_step"] += 1
        s = state["opt_step"]
        el = time.time() - t0
        rec = {"step": s, "of": total, "loss": float(np.mean(run_loss)), "lr": opt.param_groups[0]["lr"],
               "tokens_per_s": round(toks / el, 1), "eta_min": round(el / max(1, k) * (total * a.accum - state["micro"]) / 60, 1)}
        run_loss = []
        if s % a.eval_every == 0 or s == total:
            rec["val_loss"] = val_loss()
        print(json.dumps(rec), flush=True)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if s % a.save_every == 0 or s == total:
            save(last)
    adapter = os.path.join(a.out, "adapter")
    save(adapter)
    print(f"done: {state['opt_step']} optimizer steps; adapter in {adapter}")


if __name__ == "__main__":
    main()
