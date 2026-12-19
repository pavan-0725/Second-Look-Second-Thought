"""Step 2.3 check (proposal §11): what the rollout labels look like before any controller is trained.

Per scene: h0 accuracy / E; per action type the mean change in A and E, the share of rows with delta = 0 (if
>> 90%, the labels are too sparse: revisit alpha / E), fix rate (wrong -> right), harm rate (right -> wrong),
added latency and input tokens; and depth-1 policies on the same clips: always stop / replay / change-point
search, and the best action per clip (the oracle a controller can at most reach).

  python -m stc.controller.analyze_rollouts results/rollouts_v1_dx.jsonl [--alpha 0.3]
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from stc.controller.features import action_type


def report(path, alpha):
    R = [json.loads(l) for l in open(path)]
    print(f"\n##### {path}  ({len(R)} records, checkpoint {R[0]['frozen_id']}, GPU {R[0].get('gpu', '?')})")
    for task in [t for t in ("box", "colorcups") if any(r["task"] == t for r in R)]:
        H = {r["clip_id"]: r for r in R if r["task"] == task and r["kind"] == "hist"}
        acts = [r for r in R if r["task"] == task and r["kind"] == "action" and r["clip_id"] in H]
        for r in acts:
            r["type"] = action_type(r, H[r["clip_id"]])
            r["d"] = alpha * (r["Aa"] - r["A0"]) + (1 - alpha) * (r["Ea"] - r["E0"])
        print(f"\n=== {task}: {len(H)} clips, {len(acts)} action rows, alpha={alpha} ===")
        print(f"  h0 (u16 + log): acc {100 * np.mean([h['A'] for h in H.values()]):.1f}%  "
              f"E {np.mean([h['E'] for h in H.values()]):.2f}  vis_cov {np.mean([h['vis_coverage'] for h in H.values()]):.2f}  "
              f"parse {100 * np.mean([h['parse_ok'] for h in H.values()]):.1f}%  "
              f"stated=replay {100 * np.mean([h['stated'] == h['replayed'] for h in H.values()]):.1f}%")
        print(f"  {'action':14} {'n':>5} {'dA pts':>7} {'dE':>6} {'delta':>6} {'zero%':>6} {'fix%':>6} {'harm%':>6} "
              f"{'+lat_s':>6} {'+in_tok':>7}")
        for t in ("search_cp", "search_window", "verify_logged", "verify_change", "replay", "stop"):
            x = [r for r in acts if r["type"] == t]
            if not x:
                continue
            wrong, right = [r for r in x if not r["A0"]], [r for r in x if r["A0"]]
            fix = 100 * np.mean([r["Aa"] for r in wrong]) if wrong else float("nan")
            harm = 100 * np.mean([1 - r["Aa"] for r in right]) if right else float("nan")
            print(f"  {t:14} {len(x):5d} {100 * np.mean([r['Aa'] - r['A0'] for r in x]):+7.1f} "
                  f"{np.mean([r['Ea'] - r['E0'] for r in x]):+6.2f} {np.mean([r['d'] for r in x]):+6.3f} "
                  f"{100 * np.mean([abs(r['d']) < 1e-9 for r in x]):6.1f} {fix:6.1f} {harm:6.1f} "
                  f"{np.mean([r['latency_s_added'] for r in x]):6.2f} {np.mean([r['n_input_tokens_added'] for r in x]):7.0f}")
        nz = [r for r in acts if r["type"] != "stop"]
        zero = 100 * np.mean([abs(r["d"]) < 1e-9 for r in nz]) if nz else float("nan")
        print(f"  delta = 0 in {zero:.1f}% of non-stop rows" + ("  <-- labels too sparse (> 90%)" if zero > 90 else ""))
        by = defaultdict(list)
        for r in acts:
            by[r["clip_id"]].append(r)
        pol = {"stop": lambda xs: [r for r in xs if r["type"] == "stop"],
               "replay": lambda xs: [r for r in xs if r["type"] == "replay"],
               "search_cp": lambda xs: [r for r in xs if r["type"] == "search_cp"] or [r for r in xs if r["type"] == "stop"],
               "best (oracle)": lambda xs: [max(xs, key=lambda r: (r["d"], r["type"] == "stop"))]}
        print("  depth-1 policies on these clips (search_cp falls back to stop when nothing is unexplained):")
        for name, f in pol.items():
            pick = [f(xs)[0] for xs in by.values() if f(xs)]
            print(f"    {name:14} acc {100 * np.mean([r['Aa'] for r in pick]):5.1f}%  E {np.mean([r['Ea'] for r in pick]):.2f}  "
                  f"+lat {np.mean([r['latency_s_added'] for r in pick]):.2f}s  n={len(pick)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--alpha", type=float, default=0.3)
    a = ap.parse_args()
    for p in a.results:
        report(p, a.alpha)


if __name__ == "__main__":
    main()
