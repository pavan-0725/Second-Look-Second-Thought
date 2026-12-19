"""Tables for eval_val results (step 1.4 = base model, step 1.7 = SFT checkpoint) and the D17 gate.

  python -m stc.experiments.analyze_val results/val_base.jsonl
  python -m stc.experiments.analyze_val results/val_sft_v1.jsonl --gate --base results/val_base.jsonl
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from stc.core.metrics import balanced_accuracy  # noqa: E402

# D17 (proposal §11 step 1.7): metric -> (strict, lenient, higher_is_better)
GATE = {
    "probe balanced %":           (90, 80, True),
    "probe min class recall %":   (85, 70, True),
    "verify: none on no-event %": (80, 70, True),
    "verify: wrong none on event %": (10, 15, False),
    "log parse rate %":           (95, 95, True),
    "log F1@1s at o24":           (0.85, 0.75, True),
    "log+replay acc at o24 %":    (50, 40, True),
}
CUPS_PROBE = (33.3 + 40, 33.3 + 30)       # colored-cups probe balanced accuracy: chance + 40 / + 30


def pct(x):
    return 100 * float(np.mean(x)) if len(x) else float("nan")


def boot_balanced(rs, n=1000):
    rng = np.random.default_rng(0)
    g, p = [r["answer"] for r in rs], [r["pred"] for r in rs]
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(rs), len(rs))
        bs.append(balanced_accuracy([g[j] for j in i], [p[j] for j in i]))
    return np.percentile(bs, [2.5, 97.5])


def scene_tables(R, task):
    """Prints the tables for one scene and returns the gate metrics."""
    out = {}
    rs = [r for r in R if r["task"] == task]
    probe = [r for r in rs if r["kind"] == "probe"]
    if probe:
        b = balanced_accuracy([r["answer"] for r in probe], [r["pred"] for r in probe])
        lo, hi = boot_balanced(probe)
        rec = {c: pct([r["correct"] for r in probe if r["answer"] == c]) for c in sorted({r["answer"] for r in probe})}
        print(f"  probe   n={len(probe)}  balanced {b:.1f}% [{lo:.1f}, {hi:.1f}]  recall " +
              "  ".join(f"{c}: {v:.1f}% (n={sum(r['answer'] == c for r in probe)})" for c, v in rec.items()) +
              f"  unparsed {sum(r['pred'] is None for r in probe)}")
        out["probe balanced %"], out["probe min class recall %"] = b, min(rec.values())
    ver = [r for r in rs if r["kind"] == "verify"]
    if ver:
        ev, no = [r for r in ver if r["answer"] != "none"], [r for r in ver if r["item"] == "none"]
        dx = [r for r in ver if str(r["item"]).startswith("dx")]           # distractor-only windows (gold none)
        out["verify: none on no-event %"] = pct([r["pred"] == "none" for r in no])
        out["verify: wrong none on event %"] = pct([r["pred"] == "none" for r in ev])
        b = balanced_accuracy([r["answer"] for r in ver], [r["pred"] for r in ver])
        print(f"  verify  n={len(ver)}  balanced (incl. none) {b:.1f}%  none on no-event windows "
              f"{out['verify: none on no-event %']:.1f}% (n={len(no)})  wrongly none on events "
              f"{out['verify: wrong none on event %']:.1f}% (n={len(ev)})  predictions {dict(Counter(r['pred'] for r in ver))}")
        if dx:
            out["verify: none on distractor %"] = pct([r["pred"] == "none" for r in dx])
            print(f"          none on distractor-only windows {out['verify: none on distractor %']:.1f}% (n={len(dx)})  "
                  f"predictions {dict(Counter(r['pred'] for r in dx))}")
    logs = [r for r in rs if r["kind"] == "log"]
    if logs:
        print(f"  {'log':8} {'n':>4} {'parse%':>7} {'replay%':>8} {'stated%':>8} {'F1@.5':>6} {'F1@1':>6} {'F1@2':>6} "
              f"{'NED':>5} {'cov':>5} {'MAE':>5} {'logged/gold':>11}")
        for c in sorted({r["cond"] for r in logs}, key=lambda c: (c[0] != "u", c)):
            x = [r for r in logs if r["cond"] == c]
            mae = [r["abs_err"] for r in x if r["abs_err"] is not None]
            print(f"  {c:8} {len(x):4d} {pct([r['parse_ok'] for r in x]):7.1f} {pct([r['correct'] for r in x]):8.1f} "
                  f"{pct([r['stated_correct'] for r in x]):8.1f} {np.mean([r['f1_tau0.5'] for r in x]):6.2f} "
                  f"{np.mean([r['f1_tau1.0'] for r in x]):6.2f} {np.mean([r['f1_tau2.0'] for r in x]):6.2f} "
                  f"{np.mean([r['ned'] for r in x]):5.2f} {np.mean([r['coverage'] for r in x]):5.2f} "
                  f"{np.mean(mae) if mae else float('nan'):5.2f} "
                  f"{np.mean([r['n_logged'] for r in x]):5.1f}/{np.mean([r['n_events'] for r in x]):.1f}")
        out["log parse rate %"] = pct([r["parse_ok"] for r in logs])
        o24 = [r for r in logs if r["cond"] == "o24"]
        if o24:
            out["log F1@1s at o24"] = float(np.mean([r["f1_tau1.0"] for r in o24]))
            out["log+replay acc at o24 %"] = pct([r["correct"] for r in o24])
    for kind in ("oneshot", "textcot"):
        xs = [r for r in rs if r["kind"] == kind]
        if xs:
            parts = []
            for c in sorted({r["cond"] for r in xs}, key=lambda c: (c[0] != "u", c)):
                x = [r for r in xs if r["cond"] == c]
                mae = [r["abs_err"] for r in x if r["abs_err"] is not None]
                parts.append(f"{c} {pct([r['correct'] for r in x]):.1f}%" + (f" (MAE {np.mean(mae):.2f})" if mae else ""))
            print(f"  {kind:8} " + "   ".join(parts) + f"   n={len(xs)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--gate", action="store_true", help="judge against D17 (strict and lenient)")
    ap.add_argument("--base", default=None, help="base-model results, for the RepCount forgetting check")
    a = ap.parse_args()
    R = [json.loads(l) for l in open(a.results)]
    print(f"{os.path.basename(a.results)}  ckpt={R[0]['ckpt']}  prompt={R[0]['prompt_version']}  box wording={R[0]['wording']}")
    gate = {}
    for task in [t for t in ("box", "colorcups") if any(r["task"] == t for r in R)]:
        print(f"\n=== {task} ===")
        gate[task] = scene_tables(R, task)
    rc = [r for r in R if r["kind"] == "repcount"]
    rc_acc = pct([r["correct"] for r in rc])
    if rc:
        print(f"\n=== RepCount val (u16, report only) ===  acc {rc_acc:.1f}%  "
              f"MAE {np.mean([r['abs_err'] for r in rc if r['abs_err'] is not None]):.2f}  n={len(rc)}")
    if not a.gate:
        return

    print("\n=== D17 gate (each scene must pass) ===")
    print(f"  {'metric':34} {'scene':10} {'value':>7} {'strict':>8} {'lenient':>8}")
    verdict = {"S": True, "L": True}
    for task, vals in gate.items():
        for name, (s, l, hib) in GATE.items():
            if task == "colorcups" and name == "probe balanced %":
                s, l = CUPS_PROBE
            if task == "colorcups" and name == "probe min class recall %":
                continue                                       # D17 states only the balanced bar for colored cups
            if task == "box" or name.startswith(("probe", "verify", "log")):
                v = vals.get(name)
                if v is None:
                    print(f"  {name:34} {task:10} {'missing':>7}")
                    verdict = {"S": False, "L": False}
                    continue
                ok = {"S": v >= s if hib else v <= s, "L": v >= l if hib else v <= l}
                verdict = {k: verdict[k] and ok[k] for k in verdict}
                print(f"  {name:34} {task:10} {v:7.2f} {('pass' if ok['S'] else 'FAIL') + f' {s}':>8} "
                      f"{('pass' if ok['L'] else 'FAIL') + f' {l}':>8}")
    if a.base and rc:
        base_rc = [json.loads(l) for l in open(a.base)]
        base_rc = [r for r in base_rc if r["kind"] == "repcount"]
        if base_rc:
            drop = pct([r["correct"] for r in base_rc]) - rc_acc
            print(f"  RepCount forgetting: base {pct([r['correct'] for r in base_rc]):.1f}% -> {rc_acc:.1f}% "
                  f"({'FLAG: drop > 10 pts' if drop > 10 else 'ok'}; report only)")
    outcome = ("PASSES STRICT -> freeze (FROZEN.json) and go to Stage 2" if verdict["S"] else
               "PASSES LENIENT ONLY -> one fix round (more verify data / another epoch / rank 64), re-gate once"
               if verdict["L"] else
               "FAILS LENIENT -> inspect ~20 SFT examples for bugs; then D9-B / D10-B; discuss before switching")
    print(f"\nOUTCOME: {outcome}")


if __name__ == "__main__":
    main()
