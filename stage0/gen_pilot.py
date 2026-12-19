"""Minimal procedural state-tracking generator for the Stage 0 pilot.

Two scene types, each logging every transition at exact times:
  shell : 3 identical cups, ball shown at the start, then cups are swapped.
          Q: where is the ball at the end?  (left / middle / right)
  box   : blocks are dropped into / lifted out of an opaque box.
          Q: how many blocks are in the box at the end?  (integer)

Frames are written as JPEGs at a fixed fps (frame caching = no video decoding later).

Usage:
  python gen_pilot.py                      # pilot: 600 clips -> $DATA_ROOT/gen_pilot
Seed ranges are the split mechanism -- keep them disjoint across splits, e.g.
  pilot 900000+, SFT 0-1999, rollout 2000-3499, val 3500-3799, test 3800-4299.
"""
import argparse
import json
import math
import os

import numpy as np

import paths as cfg
from PIL import Image, ImageDraw

W, H = 448, 256            # multiples of 32 -> fixed visual-token count per frame
SLOTS = {"left": 112, "middle": 224, "right": 336}
SLOT_NAMES = ["left", "middle", "right"]
BG = (235, 235, 230)


def schedule(rng, n_events, t0, t_end, dur_rng, min_gap):
    """Sample non-overlapping (start, end) event windows inside [t0, t_end]."""
    durs = rng.uniform(*dur_rng, size=n_events)
    slack = (t_end - t0) - durs.sum() - min_gap * n_events
    if slack < 0:
        raise ValueError("events do not fit; lower n_events or durations")
    gaps = rng.dirichlet(np.ones(n_events + 1)) * slack + np.r_[min_gap * np.ones(n_events), 0]
    t, out = t0, []
    for d, g in zip(durs, gaps[:-1]):
        t += g
        out.append((round(t, 3), round(t + d, 3)))
        t += d
    return out


# ----------------------------------------------------------------------------- shell game
def make_shell(rng, fps, duration, n_events, dur_rng):
    reveal_end = 1.5
    windows = schedule(rng, n_events, reveal_end + 0.3, duration - 0.5, dur_rng, 0.25)
    cup_slot = [0, 1, 2]                      # cup c sits at slot cup_slot[c]
    ball_cup = int(rng.integers(3))
    events = []
    for (ts, te) in windows:
        i, j = sorted(rng.choice(3, size=2, replace=False).tolist())
        before = SLOT_NAMES[cup_slot[ball_cup]]
        ci, cj = cup_slot.index(i), cup_slot.index(j)
        cup_slot[ci], cup_slot[cj] = j, i
        after = SLOT_NAMES[cup_slot[ball_cup]]
        events.append({"t_start": ts, "t_end": te, "event": f"swap({SLOT_NAMES[i]},{SLOT_NAMES[j]})",
                       "entity": "ball", "before": before, "after": after})
    init_slot = SLOT_NAMES[[0, 1, 2][ball_cup]]
    answer = SLOT_NAMES[cup_slot[ball_cup]]

    def render(t):
        # replay cup positions up to time t
        slots = [0, 1, 2]
        moving = {}
        for e in events:
            a, b = [SLOT_NAMES.index(s) for s in e["event"][5:-1].split(",")]
            ca, cb = slots.index(a), slots.index(b)
            if t >= e["t_end"]:
                slots[ca], slots[cb] = b, a
            elif t >= e["t_start"]:
                p = (t - e["t_start"]) / (e["t_end"] - e["t_start"])
                moving = {ca: (a, b, p, -1), cb: (b, a, p, +1)}
                break
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 190, W, H], fill=(200, 190, 170))          # table
        lift = 45 if t < reveal_end else 0
        if t < reveal_end:                                          # ball visible under lifted cup
            bx = SLOTS[SLOT_NAMES[ball_cup]]
            d.ellipse([bx - 12, 166, bx + 12, 190], fill=(210, 40, 40))
        for c in range(3):
            if c in moving:
                a, b, p, side = moving[c]
                xa, xb = SLOTS[SLOT_NAMES[a]], SLOTS[SLOT_NAMES[b]]
                x = xa + (xb - xa) * p
                y = 190 + side * 35 * math.sin(math.pi * p)        # one cup arcs up, one down
            else:
                x, y = SLOTS[SLOT_NAMES[slots[c]]], 190
            y -= lift if (c == ball_cup) else 0
            d.polygon([(x - 34, y), (x + 34, y), (x + 24, y - 70), (x - 24, y - 70)],
                      fill=(90, 110, 150), outline=(40, 50, 70))
        return img

    transcript = [f"0.0-{reveal_end}s: the ball is shown under the {init_slot} cup."]
    transcript += [f"{e['t_start']}-{e['t_end']}s: the cups at the {e['event'][5:-1].replace(',', ' and ')} "
                   f"positions swap." for e in events]
    q = ("Three identical cups are on a table. At the start, a red ball is shown under one cup. "
         "The cups are then swapped several times. Where is the ball at the end of the video? "
         "Answer with one word: left, middle, or right.")
    return render, events, q, answer, "choice", SLOT_NAMES, transcript


# ----------------------------------------------------------------------------- box counter
def make_box(rng, fps, duration, n_events, dur_rng):
    windows = schedule(rng, n_events, 0.8, duration - 0.5, dur_rng, 0.25)
    count, events = 0, []
    for (ts, te) in windows:
        op = "add" if (count == 0 or rng.random() < 0.65) else "remove"
        before, count = count, count + (1 if op == "add" else -1)
        events.append({"t_start": ts, "t_end": te, "event": op, "entity": "box",
                       "before": before, "after": count})
    bx0, bx1, by0 = 164, 284, 140                                   # box geometry

    def render(t):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 230, W, H], fill=(200, 190, 170))
        for e in events:
            if e["t_start"] <= t < e["t_end"]:
                p = (t - e["t_start"]) / (e["t_end"] - e["t_start"])
                if e["event"] == "add":                              # enters from top-left
                    x, y = 40 + (224 - 40) * p, 10 + (by0 + 20 - 10) * p
                else:                                                # exits to top-right
                    x, y = 224 + (408 - 224) * p, (by0 + 20) - (by0 + 10) * p
                d.rectangle([x - 16, y - 16, x + 16, y + 16], fill=(50, 110, 200), outline=(20, 40, 90))
        d.rectangle([bx0, by0, bx1, 230], fill=(140, 95, 55), outline=(70, 45, 25), width=3)
        return img

    transcript = ["The box starts empty."]
    transcript += [f"{e['t_start']}-{e['t_end']}s: a block is " +
                   ("put into the box." if e["event"] == "add" else "taken out of the box.") for e in events]
    q = ("Blocks are put into or taken out of an opaque box, which starts empty. "
         "How many blocks are in the box at the end of the video? Answer with a single integer.")
    return render, events, q, str(count), "number", None, transcript


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=cfg.data("gen_pilot"))
    ap.add_argument("--seed-start", type=int, default=900000)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--task", choices=["shell", "box", "mix"], default="mix")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--min-events", type=int, default=3)
    ap.add_argument("--max-events", type=int, default=8)
    ap.add_argument("--min-dur", type=float, default=0.4, help="shortest transition (s)")
    ap.add_argument("--max-dur", type=float, default=1.0, help="longest transition (s)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    index_path = os.path.join(args.out, "index.jsonl")
    n_frames = int(round(args.duration * args.fps))
    with open(index_path, "w") as idx:          # overwrite: one index per generation run
        for k in range(args.n):
            seed = args.seed_start + k
            rng = np.random.default_rng(seed)
            task = args.task if args.task != "mix" else ("shell" if seed % 2 == 0 else "box")
            n_ev = int(rng.integers(args.min_events, args.max_events + 1))
            maker = make_shell if task == "shell" else make_box
            render, events, q, ans, atype, choices, transcript = maker(
                rng, args.fps, args.duration, n_ev, (args.min_dur, args.max_dur))
            clip_id = f"{task}_{seed}"
            fdir = os.path.join(args.out, clip_id, "frames")
            os.makedirs(fdir, exist_ok=True)
            for f in range(n_frames):
                render(f / args.fps).save(os.path.join(fdir, f"{f:06d}.jpg"), quality=90)
            meta = {"clip_id": clip_id, "source": "generator", "task": task, "seed": seed,
                    "fps": args.fps, "n_frames": n_frames, "duration": args.duration,
                    "frames_dir": os.path.join(clip_id, "frames"), "question": q, "answer": ans,
                    "answer_type": atype, "choices": choices, "events": events,
                    "transcript": " ".join(transcript)}
            with open(os.path.join(args.out, clip_id, "meta.json"), "w") as f:
                json.dump(meta, f, indent=1)
            idx.write(json.dumps(meta) + "\n")
            print(f"[{k + 1}/{args.n}] {clip_id}: {len(events)} events, answer={ans}")


if __name__ == "__main__":
    main()
