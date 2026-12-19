"""Drop VSTAT questions whose video is missing; write a QA file lmms-eval can read (step 3.3).

The official loader asserts on a missing video (lmms_eval/tasks/vstat/utils.py: doc_to_visual), so a run
over vstat_qa_clean.json crashes partway when some YouTube clips could not be downloaded. This writes the
same schema ({"data": {task: [question, ...]}, ...}) with those questions removed, plus a list of the
removed ones, and prints availability per source and per task.

Video paths in the QA file are relative to the folder holding it (lmms-eval's default video root,
<repo>/data/vstat, is that folder when the HF data sits in data/vstat/data/vstat).

Usage:
  python -m stc.experiments.vstat_filter                  # write vstat_qa_available.json + _missing.json
  python -m stc.experiments.vstat_filter --check FILE     # exit 1 if any question in FILE has no video
  export VSTAT_QA_PATH="$DATA_ROOT/vstat/data/vstat/vstat_qa_available.json"

Report VSTAT on the available questions only, with the excluded count per source next to the score.
"""
import argparse
import json
import os
import sys
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import paths as cfg  # noqa: E402

DEFAULT_QA = cfg.data("vstat", "data", "vstat", "vstat_qa_clean.json")


def split_available(payload, root):
    """-> (payload with only questions whose video exists, list of removed questions)."""
    kept, missing = {}, []
    for task, qs in payload["data"].items():
        kept[task] = []
        for q in qs:
            (kept[task] if os.path.exists(os.path.join(root, q["video_path"])) else missing).append(q)
    return dict(payload, data=kept), missing


def report(payload, missing):
    total, gone = Counter(), Counter()
    task_total, task_gone = Counter(), Counter()
    for task, qs in payload["data"].items():
        for q in qs:
            total[q["video_source"]] += 1
            task_total[task] += 1
    for q in missing:
        gone[q["video_source"]] += 1
        task_gone[q["source_task"]] += 1
    n = sum(total.values())
    print(f"{n} questions, {len(missing)} with missing video "
          f"({len({q['video_path'] for q in missing})} distinct files)")
    for s in sorted(total):
        print(f"  {s:15} {total[s] - gone[s]:5d} / {total[s]:5d} available")
    for t in sorted(task_gone):
        print(f"  task {t:20} {task_total[t] - task_gone[t]:3d} / {task_total[t]:3d} available")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default=DEFAULT_QA, help="official QA file (default: %(default)s)")
    ap.add_argument("--out", default=None, help="default: vstat_qa_available.json next to --qa")
    ap.add_argument("--check", default=None, metavar="FILE",
                    help="only verify that every question in FILE has its video; exit 1 otherwise")
    args = ap.parse_args()

    path = args.check or args.qa
    root = os.path.dirname(os.path.abspath(path))
    payload = json.load(open(path))
    kept, missing = split_available(payload, root)
    report(payload, missing)
    if args.check:
        sys.exit(1 if missing else 0)

    out = args.out or os.path.join(root, "vstat_qa_available.json")
    miss_path = os.path.splitext(out)[0] + "_missing.json"
    json.dump(kept, open(out, "w"), indent=1)
    json.dump(missing, open(miss_path, "w"), indent=1)
    print(f"wrote {out}\nwrote {miss_path}")


if __name__ == "__main__":
    main()
