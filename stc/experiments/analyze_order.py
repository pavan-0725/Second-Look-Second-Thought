"""Step 1.1 analysis: is the answer bias positional or tied to the option words?

For each results file and task: accuracy / balanced accuracy, how often each DISPLAYED POSITION is picked,
and how often each LABEL is picked. Under random order, a positional bias shows as one position picked
far more than 1/n while the label shares follow the gold; a word bias shows the opposite.
Stage 0 files (no options_shown field) are read as fixed order.

  python -m stc.experiments.analyze_order results_temp/probe.jsonl results/probe_reversed.jsonl results/probe_random.jsonl
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
from stc.model import prompts as P  # noqa: E402

FIXED = {("box", "probe"): ["in", "out"], ("shell", "probe"): P.SHELL_PAIRS}


def shown(r):
    return r.get("options_shown") or FIXED.get((r["task"], r["cond"]), ["left", "middle", "right"])


def balanced(rs):
    return 100 * np.mean([np.mean([r["correct"] for r in rs if r["answer"] == c])
                          for c in sorted({r["answer"] for r in rs})])


def balanced_ci(rs, n=1000):
    rng = np.random.default_rng(0)
    bs = [balanced([rs[i] for i in rng.integers(0, len(rs), len(rs))]) for _ in range(n)]
    return np.percentile(bs, [2.5, 97.5])


def report(path):
    R = [json.loads(l) for l in open(path)]
    mode = R[0].get("order_mode", "fixed") + ("" if R[0].get("wording", "inout") == "inout" else f"/{R[0]['wording']}")
    for task, cond in sorted({(r["task"], r["cond"]) for r in R}):
        rs = [r for r in R if (r["task"], r["cond"]) == (task, cond)]
        if rs[0]["answer"] not in shown(rs[0]):                 # numeric answers (box counts): no options
            continue
        k = len(shown(rs[0]))
        pos = Counter(shown(r).index(r["pred"]) for r in rs if r["pred"] in shown(r))
        gpos = Counter(shown(r).index(r["answer"]) for r in rs)
        lab, glab = Counter(r["pred"] for r in rs), Counter(r["answer"] for r in rs)
        n = len(rs)
        lo, hi = balanced_ci(rs)
        print(f"\n{os.path.basename(path)}  [{task}, {rs[0]['cond']}, order={mode}]  n={n}  "
              f"acc={100 * np.mean([r['correct'] for r in rs]):.1f}%  balanced={balanced(rs):.1f}% "
              f"[{lo:.1f}, {hi:.1f}]  chance={100 / k:.1f}%  unparsed={lab[None]}")
        print("  picked position  " + "  ".join(f"#{i + 1}: {100 * pos[i] / n:5.1f}%" for i in range(k))
              + "   | gold position " + "  ".join(f"#{i + 1}: {100 * gpos[i] / n:4.1f}%" for i in range(k)))
        labels = sorted(glab)
        print("  picked label     " + "  ".join(f"{c}: {100 * lab[c] / n:5.1f}%" for c in labels)
              + "   | gold label " + "  ".join(f"{c}: {100 * glab[c] / n:4.1f}%" for c in labels))
        print("  recall           " + "  ".join(
            f"{c}: {100 * np.mean([r['correct'] for r in rs if r['answer'] == c]):5.1f}%" for c in labels))
        top_pos, top_lab = max(pos.values(), default=0) / n, max(lab.values()) / n
        if mode.startswith("random"):
            verdict = ("POSITIONAL (one display position dominates)" if top_pos >= 0.7 and top_pos > top_lab + 0.2
                       else "WORD/CONTENT (one label dominates whatever its position)" if top_lab >= 0.7
                       else "no single dominant answer")
            print(f"  heuristic: {verdict}  (top position {100 * top_pos:.0f}%, top label {100 * top_lab:.0f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    for p in ap.parse_args().results:
        if os.path.exists(p):
            report(p)
        else:
            print(f"\n(missing: {p})")


if __name__ == "__main__":
    main()
