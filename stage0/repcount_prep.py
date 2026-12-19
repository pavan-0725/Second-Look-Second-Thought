"""Convert RepCount Part A videos + annotations into the pilot's clip format.

Each repetition cycle becomes a transition (count n-1 -> n). Frames are cached as JPEGs
at a fixed fps, resized so both sides are multiples of 32 (long side <= --max-side).

Assumed annotation CSV layout (check against your copy!): columns 'type', 'name', 'count',
then L1, L2, ... holding start/end frame indices of each cycle in pairs (L1-L2 = cycle 1, ...).

Usage:
  python repcount_prep.py                  # finds $DATA_ROOT/Repcount/**/annotation/valid.csv + video/valid
  python repcount_prep.py --split test     # -> $DATA_ROOT/repcount_test
"""
import argparse
import csv
import json
import os
import re

import cv2

import paths as cfg


def fit32(w, h, max_side):
    s = min(1.0, max_side / max(w, h))
    return max(32, int(w * s) // 32 * 32), max(32, int(h * s) // 32 * 32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid", help="train / valid / test")
    ap.add_argument("--csv", default=None, help="override: annotation CSV (auto-found under $DATA_ROOT/Repcount)")
    ap.add_argument("--videos", default=None, help="override: video folder for the split")
    ap.add_argument("--out", default=None, help="default: $DATA_ROOT/repcount_<split>")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if not (args.csv and args.videos):
        found_csv, found_vid = cfg.find_repcount(args.split)
        args.csv, args.videos = args.csv or found_csv, args.videos or found_vid
    args.out = args.out or cfg.data(f"repcount_{args.split}")
    print(f"csv={args.csv}\nvideos={args.videos}\nout={args.out}")
    os.makedirs(args.out, exist_ok=True)

    # normalise header names: strip spaces, lower-case 'name'/'count'/'type'; keep L<k> as-is
    raw = list(csv.DictReader(open(args.csv, newline="", encoding="utf-8-sig")))
    def norm(k):
        k = (k or "").strip()
        return k if re.fullmatch(r"L\d+", k) else k.lower()
    rows = [{norm(k): (v or "") for k, v in row.items()} for row in raw]
    for need in ("name", "count"):
        if need not in rows[0]:
            raise KeyError(f"CSV has no '{need}' column; header is {list(raw[0].keys())[:8]}")
    if args.limit:
        rows = rows[: args.limit]
    lcols = sorted([c for c in rows[0] if re.fullmatch(r"L\d+", c)], key=lambda c: int(c[1:]))
    with open(os.path.join(args.out, "index.jsonl"), "w") as idx:
        for r in rows:
            name = r["name"].strip()
            vpath = os.path.join(args.videos, name)
            if not os.path.exists(vpath) and not os.path.splitext(name)[1]:   # name without extension
                vpath = next((vpath + e for e in (".mp4", ".avi", ".mov", ".mkv") if os.path.exists(vpath + e)), vpath)
            cap = cv2.VideoCapture(vpath)
            if not cap.isOpened():
                print("MISSING", vpath)
                continue
            vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            nsrc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            dur = nsrc / vfps
            n = int(dur * args.fps)
            clip_id = "repcount_" + os.path.splitext(name)[0]
            fdir = os.path.join(args.out, clip_id, "frames")
            os.makedirs(fdir, exist_ok=True)
            want = {min(nsrc - 1, int(round(k / args.fps * vfps))): k for k in range(n)}
            f, size = 0, None
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if f in want:
                    if size is None:
                        size = fit32(frame.shape[1], frame.shape[0], args.max_side)
                    cv2.imwrite(os.path.join(fdir, f"{want[f]:06d}.jpg"), cv2.resize(frame, size),
                                [cv2.IMWRITE_JPEG_QUALITY, 90])
                f += 1
            cap.release()
            n = len(os.listdir(fdir))                                 # frames actually written

            vals = [float(r[c]) for c in lcols if r[c].strip() not in ("", "nan", "NaN")]
            events = []
            for k in range(0, len(vals) - 1, 2):
                events.append({"t_start": round(vals[k] / vfps, 3), "t_end": round(vals[k + 1] / vfps, 3),
                               "event": "repetition", "entity": "count", "before": k // 2, "after": k // 2 + 1})
            count = int(float(r["count"]))
            if count != len(events):
                print(f"WARN {name}: count={count} but {len(events)} annotated cycles")
            action = r.get("type", "").strip() or "the action"
            meta = {"clip_id": clip_id, "source": "repcount", "task": "repcount", "fps": args.fps,
                    "n_frames": n, "duration": round(dur, 2), "frames_dir": os.path.join(clip_id, "frames"),
                    "question": f"How many times is the {action} repetition performed in this video? "
                                "Answer with a single integer.",
                    "answer": str(count), "answer_type": "number", "choices": None, "events": events,
                    "transcript": " ".join(f"Repetition {i + 1}: {e['t_start']}-{e['t_end']}s."
                                           for i, e in enumerate(events))}
            idx.write(json.dumps(meta) + "\n")
            print(f"{clip_id}: {n} frames, count={count}")


if __name__ == "__main__":
    main()
