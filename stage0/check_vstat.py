"""Find VSTAT questions whose video files are missing, and write a filtered QA file.

VSTAT's lmms-eval task can hang silently when a referenced video is missing, so run this
after the YouTube download and point VSTAT_QA_PATH at the filtered file.

The QA schema isn't documented, so video paths are found heuristically: any string field
ending in a video extension (or a list of them) is treated as a path relative to --root.
Check the printed sample against one entry of vstat_qa_clean.json before trusting it.

Usage:
  python check_vstat.py --qa data/vstat/vstat_qa_clean.json --root data/vstat \
      --out data/vstat/vstat_qa_available.json
  export VSTAT_QA_PATH=$(pwd)/data/vstat/vstat_qa_available.json
"""
import argparse
import json
import os
from collections import Counter

import paths as cfg

EXTS = (".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v")
SOURCE_KEYS = ("source", "split", "subset", "category", "data_source", "domain")


def video_paths(entry):
    out = []
    for v in entry.values():
        vals = v if isinstance(v, list) else [v]
        out += [x for x in vals if isinstance(x, str) and x.lower().endswith(EXTS)]
    return out


def resolve(p, root):
    for cand in (p, os.path.join(root, p), os.path.join(root, os.path.basename(p))):
        if os.path.exists(cand):
            return cand
    return None


def find_qa(base):
    """Find the VSTAT QA json anywhere under base (prefers vstat_qa_clean.json)."""
    if not os.path.isdir(base):
        raise SystemExit(f"{base} does not exist. Download VSTAT first, or set DATA_ROOT / pass --qa.")
    hits = []
    for dp, dn, fn in os.walk(base):
        dn[:] = [d for d in dn if not d.startswith(".")]          # skip .cache etc.
        hits += [os.path.join(dp, f) for f in fn if f.startswith("vstat_qa") and f.endswith(".json")
                 and "available" not in f and "missing" not in f]
    if hits:
        hits.sort(key=lambda p: (os.path.basename(p) != "vstat_qa_clean.json", p.count(os.sep)))
        return hits[0]
    listing = []
    for dp, dn, fn in os.walk(base):
        depth = dp[len(base):].count(os.sep)
        if depth > 2:
            continue
        listing.append(f"  {dp[len(base):] or '.'}/  ({len(fn)} files: {', '.join(sorted(fn)[:6])}{' ...' if len(fn) > 6 else ''})")
    raise SystemExit(f"No vstat_qa*.json found under {base}. The HF download may be incomplete.\n"
                     "What is there (2 levels):\n" + "\n".join(listing[:30]) +
                     "\nRe-run:  hf download nyu-visionx/VSTAT --repo-type dataset --local-dir <data>/vstat")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default=None, help="default: search $DATA_ROOT/vstat for vstat_qa*.json")
    ap.add_argument("--root", default=None, help="video root; default: folder holding the QA file")
    ap.add_argument("--out", default=cfg.data("vstat", "vstat_qa_available.json"))
    args = ap.parse_args()
    if args.qa is None:
        args.qa = find_qa(cfg.data("vstat"))
    args.root = args.root or os.path.dirname(os.path.abspath(args.qa))
    print(f"qa={args.qa}\nroot={args.root}")

    data = json.load(open(args.qa))
    container_key = None
    if isinstance(data, dict):                       # e.g. {"data": [...]} or {"questions": [...]}
        container_key = next(k for k, v in data.items() if isinstance(v, list))
        entries = data[container_key]
    else:
        entries = data

    print("sample entry keys:", sorted(entries[0].keys()))
    print("sample video paths:", video_paths(entries[0]))

    src_key = next((k for k in SOURCE_KEYS if k in entries[0]), None)
    keep, missing, no_path = [], [], 0
    per_src = Counter()
    per_src_missing = Counter()
    for e in entries:
        paths = video_paths(e)
        src = str(e.get(src_key, "all")) if src_key else "all"
        per_src[src] += 1
        if not paths:
            no_path += 1
            keep.append(e)                           # can't tell; keep and report
            continue
        absent = [p for p in paths if resolve(p, args.root) is None]
        if absent:
            missing.append({"entry": e, "missing": absent})
            per_src_missing[src] += 1
        else:
            keep.append(e)

    print(f"\n{len(entries)} questions, {len(missing)} with missing video, "
          f"{no_path} with no detectable video path (kept)")
    for s in sorted(per_src):
        print(f"  {s:20} {per_src[s] - per_src_missing[s]:5d} / {per_src[s]:5d} available")
    n_vid = len({p for m in missing for p in m["missing"]})
    print(f"{n_vid} distinct missing video files")

    out = dict(data, **{container_key: keep}) if container_key else keep
    json.dump(out, open(args.out, "w"), indent=1)
    miss_path = os.path.splitext(args.out)[0] + "_missing.json"
    json.dump(missing, open(miss_path, "w"), indent=1)
    print(f"wrote {args.out}\nwrote {miss_path}  (keep this to document exclusions / email the authors)")


if __name__ == "__main__":
    main()