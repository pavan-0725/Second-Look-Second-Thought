"""Stage 0 pilot runner: Qwen3-VL-2B under matched-budget frame-selection conditions.

Conditions (base = 16 uniform frames):
  u{K}   uniform K frames                      e.g. u16 u24 u32
  r{K}   u16 + (K-16) random extra frames      e.g. r24 r32   <- "more frames" control
  o{K}   u16 + (K-16) frames on gold transitions (uncovered ones first)   e.g. o24 o32
  text   no frames; gold event transcript + question  <- reasoning ceiling (answer only)
  textcot  same, but the model may reason step by step first (384 new tokens)
  probe  single-transition perception: dense frames around ONE event, asking what happened
         (box: in/out, chance 50%; shell: which two positions swapped, chance 33%).
         Generator clips only; --probe-per-clip events per clip (default 3).

Frames are passed as timestamped images ("t=3.2s" + image), so irregular sampling
needs no special handling. Results are appended to a JSONL file; reruns resume.

Usage:
  python pilot_run.py --index data/gen_pilot/index.jsonl data/repcount_val/index.jsonl \
      --conditions u16 u24 u32 r24 r32 o24 o32 text --out results/pilot.jsonl
  python pilot_run.py --conditions probe --out results/probe.jsonl
  python pilot_run.py --conditions textcot --limit 200 --out results/textcot.jsonl
  python pilot_run.py ... --dry-run     # no model; random answers, to test the plumbing
"""
import argparse
import json
import os
import re
import time
import zlib

import numpy as np

import paths as cfg

BASE_K = 16


# ----------------------------------------------------------------------------- frame selection
def uniform(n, k):
    return sorted({min(n - 1, int((i + 0.5) * n / k)) for i in range(k)})


def is_covered(ev, idx, fps):
    return any(ev["t_start"] <= i / fps <= ev["t_end"] for i in idx)


def coverage(idx, events, fps):
    if not events:
        return 1.0
    return sum(is_covered(e, idx, fps) for e in events) / len(events)


def random_extra(base, n, k_total, rng):
    pool = np.setdiff1d(np.arange(n), base)
    add = rng.choice(pool, size=min(len(pool), k_total - len(base)), replace=False)
    return sorted(set(base) | set(int(a) for a in add))


def oracle_extra(base, n, k_total, events, fps, rng):
    chosen, budget = set(base), k_total - len(base)
    unc = [e for e in events if not is_covered(e, base, fps)]
    cov = [e for e in events if is_covered(e, base, fps)]
    for frac in (0.5, 0.25, 0.75):                    # mid-points first, then quarter points
        for e in unc + cov:
            if budget == 0:
                break
            f = int(round((e["t_start"] + frac * (e["t_end"] - e["t_start"])) * fps))
            f = min(max(f, 0), n - 1)
            if f not in chosen:
                chosen.add(f)
                budget -= 1
    if budget > 0:                                    # fewer transitions than budget: pad randomly
        return random_extra(sorted(chosen), n, k_total, rng)
    return sorted(chosen)


def select(cond, meta, rng):
    n, fps = meta["n_frames"], meta["fps"]
    if cond in ("text", "textcot"):
        return []
    kind, k = cond[0], int(cond[1:])
    if kind == "u":
        return uniform(n, k)
    base = uniform(n, BASE_K)
    if kind == "r":
        return random_extra(base, n, k, rng)
    if kind == "o":
        return oracle_extra(base, n, k, meta["events"], fps, rng)
    raise ValueError(cond)


# ----------------------------------------------------------------------------- prompting / scoring
SUFFIX = "\nRespond with only the final answer, in the form 'Answer: <answer>'."
COT_SUFFIX = ("\nThink step by step: go through the events in order and write down the state after "
              "each one. Then end with the final answer on its own line, in the form 'Answer: <answer>'.")
MAX_NEW = {"textcot": 384, "probe": 16}
NUM_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
PAIRS = ["left-middle", "middle-right", "left-right"]


def probe_window(ev, n, fps, margin=0.2, cap=12):
    lo = max(0, int((ev["t_start"] - margin) * fps))
    hi = min(n - 1, int(np.ceil((ev["t_end"] + margin) * fps)))
    idx = list(range(lo, hi + 1))
    if len(idx) > cap:
        idx = [idx[int(round(j))] for j in np.linspace(0, len(idx) - 1, cap)]
    return idx


def probe_question(meta, ev):
    if meta["task"] == "box":
        q = ("These frames show a short moment from a video in which blocks are put into or taken out "
             "of an opaque box. During this moment, was a block put into the box or taken out of it? "
             "Answer with one word: in or out.")
        return q, ("in" if ev["event"] == "add" else "out"), ["in", "out"]
    a, b = ev["event"][5:-1].split(",")
    q = ("These frames show a short moment from a video in which two of three identical cups swap "
         "positions. Which two positions swapped? Answer with one of: left-middle, middle-right, left-right.")
    return q, f"{a}-{b}", PAIRS


def parse_probe(raw, task):
    tail = raw.split("Answer:")[-1] if "Answer:" in raw else raw
    if task == "box":
        m = re.search(r"\b(in|into|out)\b", tail, re.I)
        return None if not m else ("out" if m.group(1).lower() == "out" else "in")
    found = [w for w in ("left", "middle", "right") if re.search(rf"\b{w}\b", tail, re.I)]
    return "-".join(found) if len(found) == 2 else None


def build_messages(meta, idx, cot=False):
    if not idx:  # text ceiling
        content = [{"type": "text", "text": "Here is an exact description of what happens in a video.\n"
                    + meta["transcript"] + "\n\n" + meta["question"] + (COT_SUFFIX if cot else SUFFIX)}]
        return content, []
    content = [{"type": "text", "text": "The following frames are sampled from a video in time order. "
                "Each frame is preceded by its timestamp.\n"}]
    paths = []
    for i in idx:
        content.append({"type": "text", "text": f"t={i / meta['fps']:.1f}s"})
        content.append({"type": "image"})
        paths.append(os.path.join(meta["frames_dir"], f"{i:06d}.jpg"))
    content.append({"type": "text", "text": "\n" + meta["question"] + SUFFIX})
    return content, paths


def parse(raw, meta):
    """Final answer from the LAST 'Answer: X' (matters for textcot); falls back to the raw text."""
    ms = re.findall(r"answer\s*[:\-]?\s*\**\s*([A-Za-z]+|-?\d+)", raw, re.I)
    tok = ms[-1] if ms else (raw.strip().split()[0] if raw.strip() else "")
    if meta["answer_type"] == "number":
        if tok.lower() in NUM_WORDS:
            return NUM_WORDS[tok.lower()]
        m2 = re.search(r"-?\d+", tok) or re.search(r"-?\d+", raw.split("Answer:")[-1])
        return m2.group(0) if m2 else None
    tok = tok.lower()
    if tok in meta["choices"]:
        return tok
    tail = raw.split("Answer:")[-1]
    for c in meta["choices"]:                          # fallback: first choice word in the answer part
        if re.search(rf"\b{c}\b", tail, re.I):
            return c
    return None


def score(pred, meta):
    if pred is None:
        return False, None
    if meta["answer_type"] == "number":
        err = abs(int(pred) - int(meta["answer"]))
        return err == 0, err
    return pred == meta["answer"], None


# ----------------------------------------------------------------------------- model
class Runner:
    def __init__(self, model_name, dry_run):
        self.dry = dry_run
        if dry_run:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()

    def __call__(self, content, paths, meta, rng, max_new=24, choices=None):
        if self.dry:
            pool = choices or meta["choices"]
            fake = rng.choice(pool) if pool else str(rng.integers(0, 6))
            return f"Answer: {fake}", 0
        from PIL import Image
        msgs = [{"role": "user", "content": content}]
        prompt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        images = [Image.open(p).convert("RGB") for p in paths] or None
        inputs = self.proc(text=[prompt], images=images, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        n_in = inputs["input_ids"].shape[1]
        return self.proc.batch_decode(out[:, n_in:], skip_special_tokens=True)[0], n_in


def run_probes(meta, args, runner, done, fout):
    if meta["task"] not in ("box", "shell") or not meta["events"]:
        return
    rng = np.random.default_rng(zlib.crc32(f"{args.seed}|{meta['clip_id']}|probe".encode()))
    k = min(args.probe_per_clip, len(meta["events"]))
    for ei in sorted(rng.choice(len(meta["events"]), size=k, replace=False).tolist()):
        if (meta["clip_id"], "probe", ei) in done:
            continue
        ev = meta["events"][ei]
        idx = probe_window(ev, meta["n_frames"], meta["fps"])
        q, gold, choices = probe_question(meta, ev)
        content = [{"type": "text", "text": "The following frames are consecutive frames from a short "
                    "moment of a video, each preceded by its timestamp.\n"}]
        paths = []
        for i in idx:
            content += [{"type": "text", "text": f"t={i / meta['fps']:.1f}s"}, {"type": "image"}]
            paths.append(os.path.join(meta["frames_dir"], f"{i:06d}.jpg"))
        content.append({"type": "text", "text": "\n" + q + SUFFIX})
        t0 = time.time()
        raw, n_in = runner(content, paths, meta, rng, max_new=MAX_NEW["probe"], choices=choices)
        pred = parse_probe(raw, meta["task"])
        rec = {"clip_id": meta["clip_id"], "source": meta["source"], "task": meta["task"], "cond": "probe",
               "event_idx": ei, "event": ev["event"], "dur": round(ev["t_end"] - ev["t_start"], 3),
               "k": len(idx), "frames": idx, "answer": gold, "pred": pred, "raw": raw,
               "correct": pred == gold, "abs_err": None, "coverage": None,
               "n_input_tokens": n_in, "latency_s": round(time.time() - t0, 3)}
        fout.write(json.dumps(rec) + "\n")
        fout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", nargs="+",
                    default=[cfg.data("gen_pilot", "index.jsonl"), cfg.data("repcount_valid", "index.jsonl")])
    ap.add_argument("--conditions", nargs="+", default=["u16", "u24", "u32", "r24", "r32", "o24", "o32", "text"])
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--out", default=cfg.results("pilot.jsonl"))
    ap.add_argument("--limit", type=int, default=None, help="max clips per index file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-per-clip", type=int, default=3, help="events probed per generator clip")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    metas = []
    for p in args.index:
        if not os.path.exists(p):
            print(f"SKIP index {p}: not found")
            continue
        rows = [json.loads(l) for l in open(p)]
        root = os.path.dirname(os.path.abspath(p))
        for m in rows:                                 # frames_dir is stored relative to the index
            if not os.path.isabs(m["frames_dir"]):
                m["frames_dir"] = os.path.join(root, m["frames_dir"])
        metas += rows[: args.limit] if args.limit else rows

    done = set()
    if os.path.exists(args.out):
        done = {(r["clip_id"], r["cond"], r.get("event_idx", -1)) for r in map(json.loads, open(args.out))}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    runner = Runner(args.model, args.dry_run)
    skipped = []
    with open(args.out, "a") as fout:
        for meta in metas:
            fdir = meta["frames_dir"]
            n_on_disk = len(os.listdir(fdir)) if os.path.isdir(fdir) else 0
            if n_on_disk == 0:
                skipped.append(meta["clip_id"])
                print(f"SKIP {meta['clip_id']}: no frames at {fdir}")
                continue
            if n_on_disk < meta["n_frames"]:          # partially written clip: trust what's there
                print(f"WARN {meta['clip_id']}: {n_on_disk}/{meta['n_frames']} frames on disk")
                meta = dict(meta, n_frames=n_on_disk)
            for cond in args.conditions:
                if cond == "probe":
                    run_probes(meta, args, runner, done, fout)
                    continue
                if (meta["clip_id"], cond, -1) in done:
                    continue
                # same rng per (clip, cond) -> reproducible random/oracle padding
                rng = np.random.default_rng(zlib.crc32(f"{args.seed}|{meta['clip_id']}|{cond}".encode()))
                idx = select(cond, meta, rng)
                content, paths = build_messages(meta, idx, cot=(cond == "textcot"))
                t0 = time.time()
                raw, n_in = runner(content, paths, meta, rng, max_new=MAX_NEW.get(cond, 24))
                pred = parse(raw, meta)
                correct, err = score(pred, meta)
                rec = {"clip_id": meta["clip_id"], "source": meta["source"], "task": meta["task"],
                       "cond": cond, "k": len(idx), "frames": idx,
                       "coverage": coverage(idx, meta["events"], meta["fps"]) if idx else None,
                       "base_coverage": coverage(uniform(meta["n_frames"], BASE_K), meta["events"], meta["fps"]),
                       "n_events": len(meta["events"]), "answer": meta["answer"], "pred": pred,
                       "raw": raw, "correct": bool(correct), "abs_err": err,
                       "n_input_tokens": n_in, "latency_s": round(time.time() - t0, 3)}
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
            print(f"done {meta['clip_id']}")
    if skipped:
        print(f"\n{len(skipped)} clips skipped for missing frames: {skipped[:10]}{' ...' if len(skipped) > 10 else ''}")


if __name__ == "__main__":
    main()