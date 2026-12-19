"""Generate one split of one scene -> $DATA_ROOT/gen_<split>_<scene>/ (clip folders + index.jsonl).

Seed ranges are the split mechanism (proposal §6.3); never regenerate a split with other seeds.
RNG per clip = default_rng([seed, scene_id]). In v1 splits the number of events cycles through its range so
every count is equally common, and appearance is randomized. The step 1.2 'check' split keeps the plain look.

  python -m stc.gen.make_split --scene box --split val --workers 8
  python -m stc.gen.make_split --scene all --split all          # every v1 split of every scene
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import paths as cfg  # noqa: E402

from stc.gen import common, scene_box, scene_colorcups  # noqa: E402

SCENES = {"box": (0, scene_box.make), "colorcups": (1, scene_colorcups.make)}   # name -> (scene_id, maker)
# name -> first seed, clips per scene, (min, max) events, (min, max) event duration s, v1 (balanced + randomized look)
SPLITS = {
    "check":   (920000, 100, (3, 8), (0.4, 1.0), False),
    "sft":     (0, 1000, (3, 8), (0.4, 1.0), True),
    "rollout": (2000, 750, (3, 8), (0.4, 1.0), True),
    "val":     (3500, 150, (3, 8), (0.4, 1.0), True),
    "test":    (3800, 250, (3, 8), (0.4, 1.0), True),
    "hard":    (5000, 100, (9, 12), (0.4, 0.8), True),
}
FPS, DURATION = 10.0, 20.0


DX_STREAM = 99          # distractors use their own RNG stream: events, look and noise stay identical to the clean clip


def gen_one(job):
    scene, split, k, out, *rest = job
    distractors = bool(rest and rest[0])
    scene_id, make = SCENES[scene]
    seed0, _, (lo, hi), dur, v1 = SPLITS[split]
    seed = seed0 + k
    rng = np.random.default_rng([seed, scene_id])
    n_draw = int(rng.integers(lo, hi + 1))
    n_ev = lo + k % (hi - lo + 1) if v1 else n_draw
    look = common.sample_look(rng) if v1 else common.PLAIN
    render, events, q, ans, atype, choices, transcript, extra = make(rng, FPS, DURATION, n_ev, dur, look)
    n_frames = int(round(DURATION * FPS))
    if distractors:
        extra["distractors"] = common.sample_distractors(np.random.default_rng([seed, scene_id, DX_STREAM]), DURATION)
    return common.write_clip(out, f"{scene}_{seed}", render, n_frames, FPS, look, rng, task=scene, seed=seed,
                             split=split, question=q, answer=ans, answer_type=atype, choices=choices,
                             events=events, transcript=transcript, appearance=look, **extra)


def make_split(scene, split, workers, limit=None, root=None, distractors=False):
    """Writes gen_<split>_<scene>/, or gen_<split>_<scene>_dx/ with distractors (same seeds, same events)."""
    n = min(SPLITS[split][1], limit or SPLITS[split][1])
    out = os.path.join(root or cfg.DATA, f"gen_{split}_{scene}" + ("_dx" if distractors else ""))
    idx_path = os.path.join(out, "index.jsonl")
    if os.path.exists(idx_path) and sum(1 for _ in open(idx_path)) == n:
        print(f"already there: {idx_path} ({n} clips)")
        return
    os.makedirs(out, exist_ok=True)
    jobs = [(scene, split, k, out, distractors) for k in range(n)]
    with Pool(workers) as pool:
        recs = pool.map(gen_one, jobs, chunksize=4)
    with open(idx_path, "w") as f:                           # written last: its presence means "complete"
        f.writelines(json.dumps(r) + "\n" for r in recs)
    print(f"wrote {idx_path} ({n} clips)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=sorted(SCENES) + ["all"], required=True)
    ap.add_argument("--split", choices=sorted(SPLITS) + ["all"], required=True, help="'all' = every v1 split")
    ap.add_argument("--workers", type=int,     # cores this process may use (a Slurm job: its allocation)
                    default=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count())
    ap.add_argument("--limit", type=int, default=None, help="generate only the first N clips (testing)")
    ap.add_argument("--root", default=None, help="folder that gets gen_<split>_<scene>/ (default: $DATA_ROOT)")
    ap.add_argument("--distractors", action="store_true", help="add distractor motion -> gen_<split>_<scene>_dx/")
    args = ap.parse_args()
    scenes = sorted(SCENES) if args.scene == "all" else [args.scene]
    splits = [s for s in SPLITS if SPLITS[s][4]] if args.split == "all" else [args.split]
    for split in splits:
        for scene in scenes:
            make_split(scene, split, args.workers, args.limit, args.root, args.distractors)


if __name__ == "__main__":
    main()
