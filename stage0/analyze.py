"""Stage 0 analysis: per-condition accuracy, paired bootstrap of oracle vs random frames,
the coverage x correctness split at u16, and the pilot decision.

Usage:
  python analyze.py results/pilot.jsonl --threshold 5
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

import paths as cfg


def boot_diff(a, b, n=5000, seed=0):
    """Paired bootstrap over clips of mean(a - b), in accuracy points."""
    d = (np.asarray(a, float) - np.asarray(b, float)) * 100
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def report_probes(P):
    """Single-transition perception. Judged on balanced accuracy (mean per-class recall), so a model
    that always gives the commonest answer scores chance, not the majority rate."""
    print("\n=== single-transition probe (dense frames around one event) ===")
    for task in sorted({r["task"] for r in P}):
        rs = [r for r in P if r["task"] == task]
        classes = sorted({r["answer"] for r in rs})
        chance = 100 / len(classes)

        def bal(sample):
            rec = [np.mean([r["correct"] for r in sample if r["answer"] == c] or [0]) for c in classes]
            return 100 * np.mean(rec)

        acc = 100 * np.mean([r["correct"] for r in rs])
        gold = Counter(r["answer"] for r in rs)
        maj = 100 * gold.most_common(1)[0][1] / len(rs)
        b = bal(rs)
        rng = np.random.default_rng(0)
        bs = [bal([rs[i] for i in rng.integers(0, len(rs), len(rs))]) for _ in range(1000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"{task:6} n={len(rs):4d}  balanced acc={b:5.1f}%  95% CI [{lo:4.1f}, {hi:4.1f}]  chance={chance:4.1f}%"
              f"   (raw acc={acc:5.1f}%, always-commonest={maj:4.1f}%, unparsed={sum(r['pred'] is None for r in rs)})")
        for c in classes:
            g = [r for r in rs if r["answer"] == c]
            pc = [r for r in rs if r["pred"] == c]
            prec = 100 * np.mean([r["correct"] for r in pc]) if pc else float("nan")
            print(f"       class {c:13} recall={100 * np.mean([r['correct'] for r in g]):5.1f}% (n={len(g)})"
                  f"  precision={prec:5.1f}% (predicted {len(pc)}x)")
        for lo_d, hi_d in ((0, 0.6), (0.6, 0.8), (0.8, 9)):
            sub = [r for r in rs if lo_d <= r["dur"] < hi_d]
            if sub:
                print(f"       event {lo_d:.1f}-{hi_d if hi_d < 9 else 'max'}s: balanced {bal(sub):5.1f}%  (n={len(sub)})")
        if b >= 80:
            msg = "HIGH: the model reads single transitions -> transition log + rule replay is viable"
        elif b <= chance + 10:
            msg = "AT/NEAR CHANCE: little local signal -> SFT on transition logs is the critical path"
        else:
            msg = "PARTIAL: real but weak local signal -> SFT should lift it; verify can help after SFT"
        if max(gold.values()) / len(rs) > 0.6 and max(Counter(r["pred"] for r in rs).values()) / len(rs) > 0.9:
            msg += "\n       NOTE: >90% of predictions are one class -> strong answer bias; try swapping option order"
        print("       " + msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default=cfg.results("pilot.jsonl"))
    ap.add_argument("--threshold", type=float, default=5.0, help="min oracle-minus-random gain (points)")
    args = ap.parse_args()

    if not os.path.exists(args.results):
        raise SystemExit(f"No results at {args.results} -- run the pilot first (run_pilot.sh full).")
    R = [json.loads(l) for l in open(args.results)]
    probes = [r for r in R if r["cond"] == "probe"]
    R = [r for r in R if r["cond"] != "probe"]
    by = defaultdict(dict)                                   # (task) -> clip -> cond -> rec
    for r in R:
        by[r["task"]].setdefault(r["clip_id"], {})[r["cond"]] = r

    verdicts = {}
    for task, clips in sorted(by.items()):
        conds = sorted({c for v in clips.values() for c in v}, key=lambda c: (c[0] != "u", c))
        print(f"\n=== {task}  ({len(clips)} clips) ===")
        print(f"{'cond':6} {'n':>4} {'acc%':>6} {'MAE':>6} {'cov':>5} {'tokens':>7} {'lat_s':>6} {'unparsed':>8}")
        acc = {}
        for c in conds:
            rs = [v[c] for v in clips.values() if c in v]
            acc[c] = 100 * np.mean([r["correct"] for r in rs])
            errs = [r["abs_err"] for r in rs if r["abs_err"] is not None]
            covs = [r["coverage"] for r in rs if r["coverage"] is not None]
            print(f"{c:6} {len(rs):4d} {acc[c]:6.1f} {np.mean(errs) if errs else float('nan'):6.2f} "
                  f"{np.mean(covs) if covs else float('nan'):5.2f} {np.mean([r['n_input_tokens'] for r in rs]):7.0f} "
                  f"{np.mean([r['latency_s'] for r in rs]):6.2f} {sum(r['pred'] is None for r in rs):8d}")

        passed = False
        for k in (24, 32):
            o, rnd, u = f"o{k}", f"r{k}", f"u{k}"
            both = [v for v in clips.values() if o in v and rnd in v]
            if not both:
                continue
            m, lo, hi = boot_diff([v[o]["correct"] for v in both], [v[rnd]["correct"] for v in both])
            print(f"oracle{k} - random{k}: {m:+.1f} pts  95% CI [{lo:+.1f}, {hi:+.1f}]")
            if any(u in v for v in clips.values()):
                bu = [v for v in clips.values() if o in v and u in v]
                m2, lo2, hi2 = boot_diff([v[o]["correct"] for v in bu], [v[u]["correct"] for v in bu])
                print(f"oracle{k} - uniform{k}: {m2:+.1f} pts  95% CI [{lo2:+.1f}, {hi2:+.1f}]")
            passed |= (m >= args.threshold and lo > 0)

        # coverage x correctness at u16, and what oracle / random frames fix in each wrong bucket
        if any("u16" in v for v in clips.values()):
            print("u16 buckets (all transitions covered?  x  correct?):")
            for cov_all in (True, False):
                for ok in (True, False):
                    vs = [v for v in clips.values() if "u16" in v
                          and (v["u16"]["coverage"] == 1.0) == cov_all and v["u16"]["correct"] == ok]
                    line = f"  covered={str(cov_all):5} correct={str(ok):5}: {len(vs):4d}"
                    if not ok and vs:
                        for c in ("r24", "o24", "r32", "o32"):
                            fx = [v[c]["correct"] for v in vs if c in v]
                            if fx:
                                line += f"  fixed_by_{c}={100 * np.mean(fx):.0f}%"
                    print(line)

        frame_accs = [v for c, v in acc.items() if not c.startswith("text")]
        if not frame_accs:                                     # e.g. a textcot-only results file
            continue
        best_frames = max(frame_accs)
        ceil = max([acc[c] for c in ("text", "textcot") if c in acc] or [float("nan")])
        text_gap = ceil - best_frames
        if passed:
            verdicts[task] = "A: gold-transition frames beat random frames -> keep search/verify as the core"
        elif text_gap >= 20:
            verdicts[task] = f"B: frames don't help but the text ceiling (best of text/textcot) is {text_gap:.0f} pts higher -> perception bottleneck; lean on verify + log SFT"
        else:
            verdicts[task] = "C: neither helps -> make the attribution study the main deliverable"
        print("verdict:", verdicts[task])

    if probes:
        report_probes(probes)
    if not verdicts:
        return
    print("\n=== summary ===")
    for t, v in verdicts.items():
        print(f"{t:10} {v}")


if __name__ == "__main__":
    main()