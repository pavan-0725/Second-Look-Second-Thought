"""Step 2.2 (proposal §11): post-SFT pilot -- does where you look matter once the model can read events?

Reads the 'log' records of eval_val result files (one per clip variant: clean, and _dx = with distractors) and
prints, per scene: accuracy / F1@1 / visible coverage per frame condition; paired differences with 95% bootstrap
CIs (D12 rule: oracle - random >= 5 points with CI > 0); change-point vs oracle; the 2x2 buckets at u16
(all events visible? x answer correct?) and which share of each wrong bucket o24 / c24 / r24 fix.

  python -m stc.experiments.analyze_pilot results/val_sft_v1.jsonl results/val_sft_v1_dx.jsonl
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from stc.core.metrics import paired_bootstrap  # noqa: E402

PAIRS = [("o24", "r24"), ("c24", "r24"), ("o24", "c24"), ("o32", "r32"), ("c32", "r32"), ("o32", "c32"),
         ("u24", "u16"), ("u32", "u24")]


def by_clip(logs, cond):
    return {r["clip_id"]: r for r in logs if r["cond"] == cond}


def report(path):
    R = [json.loads(l) for l in open(path)]
    logs = [r for r in R if r["kind"] == "log"]
    print(f"\n##### {os.path.basename(path)}  ckpt={R[0]['ckpt']}")
    for task in [t for t in ("box", "colorcups") if any(r["task"] == t for r in logs)]:
        L = [r for r in logs if r["task"] == task]
        conds = sorted({r["cond"] for r in L}, key=lambda c: (int(c[1:]), "urco".index(c[0])))
        print(f"\n=== {task} ===")
        print(f"  {'cond':5} {'n':>4} {'acc%':>6} {'F1@1':>5} {'vis_cov':>7} {'parse%':>6} {'in_tok':>6} {'lat_s':>5}")
        for c in conds:
            x = list(by_clip(L, c).values())
            print(f"  {c:5} {len(x):4d} {100 * np.mean([r['correct'] for r in x]):6.1f} "
                  f"{np.mean([r['f1_tau1.0'] for r in x]):5.2f} {np.mean([r['vis_coverage'] for r in x]):7.2f} "
                  f"{100 * np.mean([r['parse_ok'] for r in x]):6.1f} {np.mean([r['n_input_tokens'] for r in x]):6.0f} "
                  f"{np.mean([r['latency_s'] for r in x]):5.2f}")
        print("  paired differences in accuracy (points, 95% CI):")
        for a, b in PAIRS:
            A, B = by_clip(L, a), by_clip(L, b)
            ids = sorted(set(A) & set(B))
            if not ids:
                continue
            m, lo, hi = paired_bootstrap([A[i]["correct"] for i in ids], [B[i]["correct"] for i in ids])
            note = ""
            if (a, b) in (("o24", "r24"), ("o32", "r32")):
                note = "  D12: " + ("PASS (>= 5, CI > 0)" if m >= 5 and lo > 0 else "fail")
            if (a, b) in (("o24", "c24"), ("o32", "c32")):
                note = "  change-point " + ("~ oracle (gap < 5 or CI includes 0)" if m < 5 or lo <= 0 else
                                            "below oracle")
            print(f"    {a} - {b}: {m:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]  n={len(ids)}{note}")
        U = by_clip(L, "u16")
        if U:
            print("  2x2 buckets at u16 (all events visible in >= 1 frame?  x  answer correct?) and share fixed by:")
            fixers = [c for c in ("o24", "c24", "r24") if by_clip(L, c)]
            for cov in (True, False):
                for ok in (True, False):
                    ids = [i for i, r in U.items() if (r["vis_coverage"] == 1.0) == cov and bool(r["correct"]) == ok]
                    line = f"    {'covered' if cov else 'uncovered':9} & {'correct' if ok else 'wrong':7}: {len(ids):4d}"
                    if not ok and ids:
                        for c in fixers:
                            C = by_clip(L, c)
                            line += f"   {c} fixes {100 * np.mean([bool(C[i]['correct']) for i in ids if i in C]):5.1f}%"
                    print(line)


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
