"""Fill gaps in RepCount frame numbering (step 3.2 data fix, 2026-12-07).

stage0/repcount_prep.py (frozen) maps each 10 fps target frame k to a source frame; when two k map to the same
source frame, only one JPEG is written, so a clip can have gaps (repcount_test: repcount_train151 has 86 files
numbered 000000..000099). The samplers assume frames 0..n_frames-1 exist. This fills every missing index with a
copy of the previous existing frame (what the video shows at that time at 10 fps) and sets n_frames to last + 1.
Nothing is deleted; the old index is kept as index.jsonl.bak_gaps. Idempotent.

  python -m stc.experiments.repcount_fill_gaps "$DATA_ROOT/repcount_test/index.jsonl"
"""
import argparse
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index")
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(a.index))
    metas = [json.loads(l) for l in open(a.index)]
    changed = 0
    for m in metas:
        fd = os.path.join(root, m["frames_dir"])
        have = sorted(int(f[:6]) for f in os.listdir(fd) if f.endswith(".jpg"))
        if have == list(range(m["n_frames"])):
            continue
        last, prev = have[-1], None
        hs = set(have)
        filled = []
        for k in range(last + 1):
            if k in hs:
                prev = k
            else:
                shutil.copyfile(os.path.join(fd, f"{prev:06d}.jpg"), os.path.join(fd, f"{k:06d}.jpg"))
                filled.append(k)
        print(f"{m['clip_id']}: {len(have)} files, n_frames {m['n_frames']} -> {last + 1}; filled {filled}")
        m["n_frames"] = last + 1
        changed += 1
    if changed:
        bak = a.index + ".bak_gaps"
        if not os.path.exists(bak):
            shutil.copyfile(a.index, bak)
        with open(a.index, "w") as f:
            for m in metas:
                f.write(json.dumps(m) + "\n")
    print(f"{changed} clips fixed in {a.index}")


if __name__ == "__main__":
    main()
