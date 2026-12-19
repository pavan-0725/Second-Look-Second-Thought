"""Step 1.5: SFT examples (proposal §11 step 1.5; D16 mix 40/30/30, <= 24 frames).

  type 1 (full)     u16 + one frame inside every event + random fill to 24 -> full log + answer
  type 2 (partial)  uniform K in {16, 20, 24} with a random phase -> log of only the events the frames show
                    (never supervise unseen events) + the state replayed from that log
  type 3 (verify)   dense window on an event or on a no-event stretch -> in / out / none (box) or the
                    destination color / none (colored cups); classes balanced: 40/40/20 (box), 80/3 each + 20 (cups)

Prompts are exactly the inference prompts (stc.model.prompts), options randomized per example.
Each line: {"id", "type", "task", "clip_id", "content", "images" (relative to $DATA_ROOT), "target"}.

  python -m stc.sft.build_sft_data --split sft --n 8000 --out-name train
  python -m stc.sft.build_sft_data --split val --n 400 --out-name val      # loss monitoring only
"""
import argparse
import json
import os
import sys
import zlib
from collections import Counter

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import paths as cfg  # noqa: E402
import pilot_run as s0  # noqa: E402

from stc.core.replay import gold_log, visible  # noqa: E402
from stc.experiments.eval_val import event_label, event_window, none_window  # noqa: E402
from stc.model import prompts as P  # noqa: E402

MAX_FRAMES = 24


def full_frames(meta, rng):
    n, fps = meta["n_frames"], meta["fps"]
    chosen = set(s0.uniform(n, 16))
    for e in meta["events"]:
        ok = [f for f in range(int(e["t_start"] * fps), int(e["t_end"] * fps) + 2) if visible(e, f / fps)]
        if not any(visible(e, i / fps) for i in chosen):
            chosen.add(int(rng.choice(ok)))
    pool = np.setdiff1d(np.arange(n), sorted(chosen))
    extra = rng.choice(pool, size=max(0, MAX_FRAMES - len(chosen)), replace=False)
    return sorted(chosen | {int(x) for x in extra})[:MAX_FRAMES]


def partial_frames(meta, rng):
    n, k = meta["n_frames"], int(rng.choice([16, 20, 24]))
    u = rng.uniform()
    return sorted({min(n - 1, int((i + u) * n / k)) for i in range(k)})


def rel(meta, paths):
    return [os.path.relpath(p, cfg.DATA) for p in paths]


def log_example(meta, frames, typ, idx):
    text, _ = P.log_prompt(meta["task"], "random", f"{meta['clip_id']}|{typ}|{idx}")
    content, paths = P.frames_content(P.OVERVIEW_HEADER, frames, meta["fps"], meta["frames_dir"], text)
    log = gold_log(meta, frames)
    if typ == "full":
        assert len(log["events"]) == len(meta["events"]), meta["clip_id"]
    return {"type": typ, "content": content, "images": rel(meta, paths),
            "target": P.log_target(meta["task"], log, meta.get("initial"))}


def verify_example(meta, frames, gold, item, wording):
    q, labels = P.verify_prompt(meta["task"], "random", f"{meta['clip_id']}|{item}", wording)
    content, paths = P.frames_content(P.WINDOW_HEADER, frames, meta["fps"], meta["frames_dir"], q + P.ANSWER_SUFFIX)
    word = P.verify_spec(meta["task"], wording)[1][gold]
    return {"type": "verify", "label": gold, "content": content, "images": rel(meta, paths), "target": f"Answer: {word}"}


def candidates(meta, wording):
    rng = np.random.default_rng(zlib.crc32(f"sft|{meta['clip_id']}".encode()))
    out = {"full": [log_example(meta, full_frames(meta, rng), "full", i) for i in range(2)],
           "partial": [log_example(meta, partial_frames(meta, rng), "partial", i) for i in range(2)],
           "verify": [verify_example(meta, event_window(e, meta), event_label(meta["task"], e), ei, wording)
                      for ei, e in enumerate(meta["events"])]}
    for j in range(2):
        w = none_window(meta, rng)
        if w:
            out["verify"].append(verify_example(meta, w, "none", f"none{j}", wording))
    return out


def take(items, n, rng):
    if len(items) < n:
        print(f"  WARNING: wanted {n}, only {len(items)} available")
    return [items[i] for i in rng.permutation(len(items))[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="sft")
    ap.add_argument("--scenes", nargs="+", default=["box", "colorcups"])
    ap.add_argument("--box-wording", choices=["inout", "enterleave"], default="inout")
    ap.add_argument("--n", type=int, default=8000, help="total examples (split evenly across scenes)")
    ap.add_argument("--mix", type=float, nargs=3, default=[0.4, 0.3, 0.3], help="full / partial / verify")
    ap.add_argument("--out-name", default="train")
    ap.add_argument("--limit", type=int, default=None, help="clips per scene (testing)")
    a = ap.parse_args()

    examples = []
    for scene in a.scenes:
        idx = cfg.data(f"gen_{a.split}_{scene}", "index.jsonl")
        root = os.path.dirname(idx)
        metas = [json.loads(l) for l in open(idx)][: a.limit]
        pool = {"full": [], "partial": [], "verify": []}
        for m in metas:
            m["frames_dir"] = os.path.join(root, m["frames_dir"])
            for typ, exs in candidates(m, a.box_wording).items():
                pool[typ] += [dict(e, task=scene, clip_id=m["clip_id"]) for e in exs]
        rng = np.random.default_rng(zlib.crc32(f"take|{scene}|{a.split}".encode()))
        n_scene = a.n // len(a.scenes)
        quota = {t: int(round(n_scene * f)) for t, f in zip(("full", "partial", "verify"), a.mix)}
        print(f"{scene}: {len(metas)} clips; candidates {({t: len(v) for t, v in pool.items()})}; quota {quota}")
        examples += take(pool["full"], quota["full"], rng) + take(pool["partial"], quota["partial"], rng)
        labels = sorted({e["label"] for e in pool["verify"]})
        shares = {l: (0.2 if l == "none" else 0.8 / (len(labels) - 1)) for l in labels}
        for l in labels:
            examples += take([e for e in pool["verify"] if e["label"] == l], int(round(quota["verify"] * shares[l])), rng)

    rng = np.random.default_rng(zlib.crc32(f"shuffle|{a.split}".encode()))
    examples = [examples[i] for i in rng.permutation(len(examples))]
    out_dir = cfg.data("sft")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{a.out_name}.jsonl")
    with open(out, "w") as f:
        for k, e in enumerate(examples):
            f.write(json.dumps({"id": f"{a.out_name}_{k}", **e}) + "\n")
    print(f"wrote {out}: {len(examples)} examples  " +
          str(Counter((e["task"], e["type"]) for e in examples)) + "  verify labels " +
          str(Counter((e["task"], e["label"]) for e in examples if e["type"] == "verify")) +
          f"  frames/example max {max(len(e['images']) for e in examples)}")


if __name__ == "__main__":
    main()
