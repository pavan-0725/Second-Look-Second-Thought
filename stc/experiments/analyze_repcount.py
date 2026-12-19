"""Step 3.2 tables: RepCount test, zero-shot (eval_val --index records; base and SFT files).

Per (checkpoint, kind, frames): exact-count accuracy, OBO (|error| <= 1, RepCount's usual metric), MAE and normalized
MAE (|error| / max(count, 1)), parse rate; for logs also F1@1 s, coverage and logged / gold events. An unparsed answer
counts as wrong with error = count (as if it said 0). Paired bootstrap on exact accuracy (same clips).

  python -m stc.experiments.analyze_repcount results/repcount_test_base.jsonl results/repcount_test_sft_v1.jsonl
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from stc.core.metrics import paired_bootstrap, rescue_bare_answers


def err(r):
    gold = int(r["answer"])
    try:
        return abs(int(r["pred"]) - gold)
    except (TypeError, ValueError):
        return gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    by = defaultdict(dict)
    for p in a.files:
        for r in rescue_bare_answers(map(json.loads, open(p))):
            kind = "log+replay" if r["kind"] == "log" else "one-shot"
            by[(r["ckpt"], kind, r["cond"])][r["clip_id"]] = r
    n_clips = len({c for d in by.values() for c in d})
    print(f"RepCount test: {n_clips} clips (zero-shot; trained on synthetic box / colored cups only)")
    print(f"  {'checkpoint / method / frames':34} {'n':>4} {'acc% [95% CI]':>19} {'OBO%':>6} {'MAE':>6} {'nMAE':>6} "
          f"{'parse%':>7} {'F1@1':>5} {'cov':>5} {'logged/gold':>12}")
    for k in sorted(by):
        rs = list(by[k].values())
        e = np.array([err(r) for r in rs], float)
        g = np.array([max(int(r["answer"]), 1) for r in rs], float)
        m, lo, hi = paired_bootstrap([r["correct"] for r in rs], np.zeros(len(rs)))
        parse = np.mean([r["parse_ok"] if "parse_ok" in r else r["pred"] is not None for r in rs])
        line = (f"  {' / '.join(k):34} {len(rs):4d} {m:5.1f} [{lo:4.1f}, {hi:4.1f}] {100 * np.mean(e <= 1):6.1f} "
                f"{e.mean():6.2f} {np.mean(e / g):6.2f} {100 * parse:7.1f}")
        if k[1] == "log+replay":
            line += (f" {np.mean([r['f1_tau1.0'] for r in rs]):5.2f} {np.mean([r['vis_coverage'] for r in rs]):5.2f} "
                     f"{np.mean([r['n_logged'] for r in rs]):5.1f} / {np.mean([r['n_events'] for r in rs]):4.1f}")
        print(line)
    pairs = [(("sft_v1", "one-shot", "u16"), ("base", "one-shot", "u16")),
             (("sft_v1", "log+replay", "u16"), ("sft_v1", "one-shot", "u16")),
             (("sft_v1", "log+replay", "o24"), ("sft_v1", "log+replay", "r24")),
             (("sft_v1", "log+replay", "c24"), ("sft_v1", "log+replay", "r24")),
             (("sft_v1", "log+replay", "o24"), ("sft_v1", "log+replay", "c24"))]
    print("  paired accuracy differences (points, 95% CI):")
    for x, y in pairs:
        if x in by and y in by:
            ids = sorted(set(by[x]) & set(by[y]))
            m, lo, hi = paired_bootstrap([by[x][i]["correct"] for i in ids], [by[y][i]["correct"] for i in ids])
            print(f"    {' / '.join(x)} - {' / '.join(y)} (n={len(ids)}): {m:+.1f} [{lo:+.1f}, {hi:+.1f}]"
                  f"{'  *' if lo > 0 or hi < 0 else ''}")


if __name__ == "__main__":
    main()
