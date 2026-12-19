"""Step 1.1: is the Stage 0 answer bias positional? Re-run Stage 0 prompts with the options reordered.

  --kind probe   single-transition probe; picks the SAME events as Stage 0 (same seed), so results pair
                 item by item with Stage 0's probe.jsonl. Box and shell (shell only for wording 'inout').
  --kind final   final answer at --cond (default u16; also text / textcot) on multiple-choice clips
                 (shell, colorcups).
  Colored cups probe: "which cup did the ball move into?" (gold = destination color, chance 1/3).

Each record keeps Stage 0's fields (so stage0/analyze.py reads it) plus the display order:
order_mode, wording, options_shown, gold_pos, pred_pos, prompt_version. Appends and resumes.

Run from the repo root:
  python -m stc.experiments.probe_order --kind probe --order random --out results/probe_random.jsonl
  python -m stc.experiments.probe_order ... --dry-run --limit 5     # no model, plumbing test
"""
import argparse
import json
import os
import re
import sys
import time
import zlib

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import paths as cfg  # noqa: E402
import pilot_run as s0  # noqa: E402

from stc.model import prompts as P  # noqa: E402


def load_metas(index_paths, limit):
    """Same as stage0 pilot_run.main: frames_dir is stored relative to its index file."""
    metas = []
    for p in index_paths:
        rows = [json.loads(l) for l in open(p)]
        root = os.path.dirname(os.path.abspath(p))
        for m in rows:
            if not os.path.isabs(m["frames_dir"]):
                m["frames_dir"] = os.path.join(root, m["frames_dir"])
        metas += rows[:limit] if limit else rows
    return metas


def parse_box_probe(raw, wording):
    if wording == "inout":
        return s0.parse_probe(raw, "box")
    tail = raw.split("Answer:")[-1] if "Answer:" in raw else raw
    m = re.search(r"\b(enter|entered|enters|leave|left|leaves)\b", tail, re.I)
    return None if not m else ("in" if m.group(1).lower().startswith("enter") else "out")


def parse_color(raw):
    tail = raw.split("Answer:")[-1] if "Answer:" in raw else raw
    found = {c for c in P.CUP_COLORS if re.search(rf"\b{c}\b", tail, re.I)}
    return found.pop() if len(found) == 1 else None


def record(meta, cond, args, labels, gold, pred, raw, n_in, t0, **extra):
    return {"clip_id": meta["clip_id"], "source": meta["source"], "task": meta["task"], "cond": cond,
            **extra, "answer": gold, "pred": pred, "raw": raw, "correct": pred == gold,
            "order_mode": args.order, "wording": args.wording, "options_shown": labels,
            "gold_pos": labels.index(gold), "pred_pos": labels.index(pred) if pred in labels else None,
            "prompt_version": P.PROMPT_VERSION, "n_input_tokens": n_in, "latency_s": round(time.time() - t0, 3)}


def run_probes(meta, args, runner, done, fout):
    if meta["task"] not in ("box", "shell", "colorcups") or not meta["events"]:
        return
    if meta["task"] != "box" and args.wording != "inout":         # alternative wordings exist for box only
        return
    # identical to stage0 run_probes -> the same events are probed
    rng = np.random.default_rng(zlib.crc32(f"{args.seed}|{meta['clip_id']}|probe".encode()))
    k = min(args.probe_per_clip, len(meta["events"]))
    for ei in sorted(rng.choice(len(meta["events"]), size=k, replace=False).tolist()):
        if (meta["clip_id"], ei) in done:
            continue
        ev = meta["events"][ei]
        idx = s0.probe_window(ev, meta["n_frames"], meta["fps"])
        item = f"{meta['clip_id']}|{ei}"
        if meta["task"] == "box":
            q, labels = P.box_probe(args.order, item, args.wording, args.seed)
            gold = "in" if ev["event"] == "add" else "out"
        elif meta["task"] == "colorcups":
            q, labels = P.colorcups_probe(args.order, item, args.seed)
            gold = ev["after"]
        else:
            q, labels = P.shell_probe(args.order, item, args.seed)
            gold = "-".join(ev["event"][5:-1].split(","))
        content = [{"type": "text", "text": "The following frames are consecutive frames from a short "
                    "moment of a video, each preceded by its timestamp.\n"}]
        paths = []
        for i in idx:
            content += [{"type": "text", "text": f"t={i / meta['fps']:.1f}s"}, {"type": "image"}]
            paths.append(os.path.join(meta["frames_dir"], f"{i:06d}.jpg"))
        content.append({"type": "text", "text": "\n" + q + s0.SUFFIX})
        t0 = time.time()
        shown = [P.BOX_WORDINGS[args.wording][1][l] for l in labels] if meta["task"] == "box" else labels
        raw, n_in = runner(content, paths, meta, rng, max_new=s0.MAX_NEW["probe"], choices=shown)
        pred = (parse_box_probe(raw, args.wording) if meta["task"] == "box"
                else parse_color(raw) if meta["task"] == "colorcups" else s0.parse_probe(raw, "shell"))
        rec = record(meta, "probe", args, labels, gold, pred, raw, n_in, t0, event_idx=ei, event=ev["event"],
                     dur=round(ev["t_end"] - ev["t_start"], 3), k=len(idx), frames=idx,
                     abs_err=None, coverage=None)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()


def run_final(meta, args, runner, done, fout):
    if meta["answer_type"] != "choice" or (meta["clip_id"], -1) in done:
        return
    rng = np.random.default_rng(zlib.crc32(f"{args.seed}|{meta['clip_id']}|{args.cond}".encode()))
    idx = s0.select(args.cond, meta, rng)
    q, labels = P.choice_question(meta, args.order, args.seed)
    content, paths = s0.build_messages(dict(meta, question=q), idx, cot=(args.cond == "textcot"))
    t0 = time.time()
    raw, n_in = runner(content, paths, meta, rng, max_new=s0.MAX_NEW.get(args.cond, 24), choices=labels)
    pred = s0.parse(raw, meta)
    rec = record(meta, args.cond, args, labels, meta["answer"], pred, raw, n_in, t0, k=len(idx), frames=idx,
                 coverage=s0.coverage(idx, meta["events"], meta["fps"]) if idx else None,
                 n_events=len(meta["events"]), abs_err=None)
    fout.write(json.dumps(rec) + "\n")
    fout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["probe", "final"], required=True)
    ap.add_argument("--order", choices=P.ORDER_MODES, required=True)
    ap.add_argument("--wording", choices=sorted(P.BOX_WORDINGS), default="inout", help="box probe wording")
    ap.add_argument("--cond", default="u16", help="frame condition for --kind final")
    ap.add_argument("--index", nargs="+", default=[cfg.data("gen_pilot", "index.jsonl")])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--limit", type=int, default=None, help="max clips per index file")
    ap.add_argument("--seed", type=int, default=0, help="keep 0 to probe the same events as Stage 0")
    ap.add_argument("--probe-per-clip", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    metas = load_metas(args.index, args.limit)
    done = set()
    if os.path.exists(args.out):
        done = {(r["clip_id"], r.get("event_idx", -1)) for r in map(json.loads, open(args.out))}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    runner = s0.Runner(args.model, args.dry_run)
    run = run_probes if args.kind == "probe" else run_final
    label = f"{args.kind} order={args.order}" + ("" if args.wording == "inout" else f" wording={args.wording}")
    print(f"{label}: {len(metas)} clips, {len(done)} items already done -> {args.out}", flush=True)
    with open(args.out, "a") as fout:
        for k, meta in enumerate(metas, 1):
            if not os.path.isdir(meta["frames_dir"]):
                print(f"SKIP {meta['clip_id']}: no frames at {meta['frames_dir']}")
                continue
            run(meta, args, runner, done, fout)
            if k % 50 == 0 or k == len(metas):
                print(f"{label}: {k}/{len(metas)} clips", flush=True)


if __name__ == "__main__":
    main()
