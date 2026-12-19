"""Step 2.3b analysis: does verify after change-point search repair the searched log?

Per scene: (1) depth-2 actions from h1 = h0 + search_cp: dA, dE, change in #logged events and F1@1, zero-delta
share, fix / harm (relative to h1), added latency; (2) two-step policies on the same clips, accuracy and cost (added
latency / mean overview latency of the file): stop, search_cp -> stop, search_cp -> verify_all, search_cp -> best
depth-2 action (oracle); with --controller also the step 2.4 controller, alone and followed by verify_all whenever
it chose search_cp; paired bootstrap of the key differences. Clips where search_cp was not a candidate (nothing
unexplained at h0) keep h0 in every search_cp policy.

  python -m stc.controller.analyze_depth2 --depth1 results/rollouts_val_v1_dx.jsonl \
      --depth2 results/rollouts_val_d2_v1_dx.jsonl --controller checkpoints/controller_v1_dx.pkl
"""
import argparse
import json
import os
import pickle
from collections import defaultdict

import numpy as np

from stc.controller import train as TR
from stc.core.metrics import paired_bootstrap

TYPES = ("verify_logged", "verify_change", "verify_all", "replay", "stop")


def d2_type(r):
    if r["action"] == "verify":
        return "verify_logged" if any(abs(r["arg"] - t) < 0.051 for t in r["logged_times_h1"]) else "verify_change"
    return r["action"]


def outcome(A, E, lat, A0):
    return {"A": A, "E": E, "lat": lat, "A0": A0}


def line(name, xs, norm):
    A = np.array([x["A"] for x in xs])
    A0 = np.array([x["A0"] for x in xs])
    fix = 100 * A[A0 == 0].mean() if (A0 == 0).any() else float("nan")
    harm = 100 * (1 - A[A0 == 1]).mean() if (A0 == 1).any() else float("nan")
    print(f"    {name:34} acc {100 * A.mean():5.1f}%  E {np.mean([x['E'] for x in xs]):.3f}  "
          f"cost {np.mean([x['lat'] for x in xs]) / norm:.2f}  fix {fix:5.1f}%  harm {harm:5.1f}%  n={len(xs)}")


def report(d1_path, d2_path, ctrl):
    R1 = [json.loads(l) for l in open(d1_path)]
    R2 = [json.loads(l) for l in open(d2_path)]
    norm = np.mean([r["latency_s"] for r in R1 if r["kind"] == "hist"]) or 1.0
    picks = {}
    if ctrl:
        clips = TR.load(d1_path)
        TR.predict(ctrl["model"], clips)
        picks = {c: TR.choose(rs, ctrl["cost"], ctrl["lambda"]) for c, (_, rs) in clips.items()}
    insample = bool(ctrl) and os.path.basename(ctrl["train"]) == os.path.basename(d1_path)
    print(f"\n##### {d2_path}  (GPU {R2[0].get('gpu', '?')}; cost unit = mean overview latency {norm:.2f} s)"
          + ("  [controller trained on these clips: its numbers here are in-sample]" if insample else ""))
    for task in ("box", "colorcups"):
        H0 = {r["clip_id"]: r for r in R1 if r["task"] == task and r["kind"] == "hist"}
        if not H0:
            continue
        S = {r["clip_id"]: r for r in R1 if r["task"] == task and r["kind"] == "action" and r["action"] == "search"
             and r["arg"] == "cp"}
        H1 = {r["clip_id"]: r for r in R2 if r["task"] == task and r["kind"] == "hist"}
        D2 = defaultdict(dict)
        for r in R2:
            if r["task"] == task and r["kind"] == "action":
                r["type"] = d2_type(r)
                D2[r["clip_id"]][(r["action"], json.dumps(r["arg"]))] = r
        print(f"\n=== {task}: {len(H0)} clips, {len(H1)} with a change-point search; h1 = h0 + search_cp ===")
        print(f"  {'depth-2 action':14} {'n':>5} {'dA pts':>7} {'dE':>6} {'dLogged':>8} {'dF1@1':>6} {'zero%':>6} "
              f"{'fix%':>6} {'harm%':>6} {'+lat_s':>6}")
        rows = [r for c in D2.values() for r in c.values()]
        for t in TYPES:
            x = [r for r in rows if r["type"] == t]
            if not x:
                continue
            wrong, right = [r for r in x if not r["A0"]], [r for r in x if r["A0"]]
            print(f"  {t:14} {len(x):5d} {100 * np.mean([r['Aa'] - r['A0'] for r in x]):+7.1f} "
                  f"{np.mean([r['Ea'] - r['E0'] for r in x]):+6.2f} "
                  f"{np.mean([r['n_logged'] - r['n_logged_h1'] for r in x]):+8.2f} "
                  f"{np.mean([r['f1_tau1.0'] - r['f1_tau1.0_h1'] for r in x]):+6.3f} "
                  f"{100 * np.mean([abs(r['delta']) < 1e-9 for r in x]):6.1f} "
                  f"{100 * np.mean([r['Aa'] for r in wrong]) if wrong else float('nan'):6.1f} "
                  f"{100 * np.mean([1 - r['Aa'] for r in right]) if right else float('nan'):6.1f} "
                  f"{np.mean([r['latency_s_added'] for r in x]):6.2f}")
        va = [D2[c][("verify_all", "null")] for c in D2 if ("verify_all", "null") in D2[c]]
        if va:
            lab = [l for r in va for _, l in r["labels"]]
            print(f"  verify_all: {np.mean([len(r['labels']) for r in va]):.1f} verifies per clip; answers "
                  f"{dict(sorted({k: lab.count(k) for k in set(map(str, lab))}.items()))}")

        def h0_out(c):
            return outcome(H0[c]["A"], H0[c]["E"], 0.0, H0[c]["A"])

        def cp_then(c, pick):
            if c not in S or c not in D2:
                return h0_out(c)
            s = S[c]
            r = pick(D2[c])
            if r is None:
                return outcome(s["Aa"], s["Ea"], s["latency_s_added"], H0[c]["A"])
            return outcome(r["Aa"], r["Ea"], s["latency_s_added"] + r["latency_s_added"], H0[c]["A"])

        ids = sorted(H0)
        pol = {"stop (h0)": {c: h0_out(c) for c in ids},
               "search_cp -> stop": {c: cp_then(c, lambda d: None) for c in ids},
               "search_cp -> verify_all": {c: cp_then(c, lambda d: d.get(("verify_all", "null"))) for c in ids},
               "search_cp -> best depth-2 (oracle)": {c: cp_then(c, lambda d: max(
                   d.values(), key=lambda r: (r["delta"], r["action"] == "stop"))) for c in ids}}
        if picks:
            ctl, ctl_va = {}, {}
            for c in ids:
                p = picks.get(c)
                if p is None:
                    ctl[c] = ctl_va[c] = h0_out(c)
                    continue
                ctl[c] = outcome(p["Aa"], p["Ea"], p["latency_s_added"], H0[c]["A"])
                ctl_va[c] = (cp_then(c, lambda d: d.get(("verify_all", "null")))
                             if p["type"] == "search_cp" else ctl[c])
            pol[f"controller (lambda {ctrl['lambda']})"] = ctl
            pol["controller -> verify_all after cp"] = ctl_va
        print("  two-step policies (cost in overview units):")
        for name, d in pol.items():
            line(name, [d[c] for c in ids], norm)
        print("  paired accuracy differences (points, 95% CI):")
        pairs = [("search_cp -> verify_all", "search_cp -> stop")]
        if picks:
            pairs += [("controller -> verify_all after cp", "search_cp -> stop"),
                      ("controller -> verify_all after cp", f"controller (lambda {ctrl['lambda']})")]
        for a, b in pairs:
            m, lo, hi = paired_bootstrap([pol[a][c]["A"] for c in ids], [pol[b][c]["A"] for c in ids])
            print(f"    {a} - {b}: {m:+.1f} [{lo:+.1f}, {hi:+.1f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth1", nargs="+", required=True)
    ap.add_argument("--depth2", nargs="+", required=True)
    ap.add_argument("--controller", default=None, help="step 2.4 pickle (adds the controller policies)")
    a = ap.parse_args()
    ctrl = pickle.load(open(a.controller, "rb")) if a.controller else None
    for d1, d2 in zip(a.depth1, a.depth2):
        report(d1, d2, ctrl)


if __name__ == "__main__":
    main()
