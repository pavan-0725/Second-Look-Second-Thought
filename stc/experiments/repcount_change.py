"""change.npy for RepCount clips (step 3.2), so the change-point baseline (c<K>) runs on real video too.

Same score as the generator writes (stc/gen/common.py: write_clip): mean |difference| of consecutive frames on
grayscale downscaled 4x, from the cached JPEGs. Skips clips that already have one.

  python -m stc.experiments.repcount_change "$DATA_ROOT/repcount_test/index.jsonl"
"""
import argparse
import json
import os

import numpy as np
from PIL import Image


def change_of(frames_dir, n_frames):
    prev, out = None, []
    for f in range(n_frames):
        img = Image.open(os.path.join(frames_dir, f"{f:06d}.jpg")).convert("L")
        g = np.asarray(img.resize((max(1, img.width // 4), max(1, img.height // 4))), np.float32)
        if prev is not None:
            out.append(float(np.abs(g - prev).mean()))
        prev = g
    return np.asarray(out, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index")
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(a.index))
    n_new = 0
    for line in open(a.index):
        m = json.loads(line)
        clip = os.path.join(root, m["clip_id"])
        path = os.path.join(clip, "change.npy")
        if not os.path.exists(path):
            np.save(path, change_of(os.path.join(root, m["frames_dir"]), m["n_frames"]))
            n_new += 1
    print(f"change.npy written for {n_new} clips in {root}")


if __name__ == "__main__":
    main()
