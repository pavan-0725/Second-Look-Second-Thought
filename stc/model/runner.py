"""Model runner: base model, or base + a LoRA adapter from stc/sft/train_lora.py. Greedy decoding.

Same loading and generation as Stage 0's Runner, plus adapter loading and output-token counts. The model is
Qwen3-VL-2B unless the environment variable STC_MODEL names another backend (stc/model/backends.py); how the frames
reach each model is defined there. dry_run returns the caller's `fake` text without loading a model.
"""
import os
import time

from stc.model import backends

MODEL = backends.spec()["id"]
EXTRA = "extra_trainable.pt"        # non-LoRA weights trained alongside the adapter (the vision-language projector)


def load_model(model_name=MODEL, adapter=None, device=None, dtype=None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    sp = backends.spec(model_name)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype or (torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else
                      torch.float16 if device == "cuda" else torch.float32)
    proc = AutoProcessor.from_pretrained(sp["id"], **backends.proc_kwargs(sp))
    model = AutoModelForImageTextToText.from_pretrained(sp["id"], dtype=dtype, device_map=device,
                                                        **backends.load_kwargs(sp))
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        extra = os.path.join(adapter, EXTRA)
        if os.path.exists(extra):
            missing, unexpected = model.load_state_dict(torch.load(extra, map_location=device), strict=False)
            if unexpected:
                raise RuntimeError(f"{len(unexpected)} unexpected keys in {extra}, e.g. {unexpected[:3]}")
    return model.eval(), proc


class Runner:
    def __init__(self, model_name=MODEL, adapter=None, dry_run=False):
        self.dry = dry_run
        self.sp = backends.spec(model_name)
        if not dry_run:
            import torch
            self.torch = torch
            self.model, self.proc = load_model(model_name, adapter)

    def __call__(self, content, paths, max_new=24, fake=""):
        """Returns (text, n_input_tokens, n_generated_tokens, latency_s)."""
        t0 = time.time()
        if self.dry:
            return fake, 0, 0, 0.0
        from PIL import Image
        images = [Image.open(p).convert("RGB") for p in paths]
        inputs = backends.to_device(backends.inputs(self.proc, self.sp, content, images), self.model, self.sp)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        n_in = inputs["input_ids"].shape[1]
        gen = out[0, n_in:]
        return backends.decode(self.proc, gen), n_in, int(gen.shape[0]), round(time.time() - t0, 3)
