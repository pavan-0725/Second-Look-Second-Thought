"""Step 2.2 / D13 follow-up: why do log + replay answers fail on the distractor clips?

For each wrong log record (default conditions o24 c24 u16): logged events that match no gold event (extras, at
tau = 1 s) and gold events nobody logged (misses); whether each extra lies in a distractor burst (+-0.3 s), by burst
kind; and how many wrong clips a perfect verify would fix, i.e. replay after deleting the extras that lie in bursts
(the verify result on distractor-only windows is ~'none').

  python -m stc.experiments.dx_errors results/val_sft_v1_dx.jsonl
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "stage0"))
import paths as cfg  # noqa: E402

from stc.core.replay import initial_state, replay  # noqa: E402

TAU, PAD = 1.0, 0.3


def unmatched(pred, gold, tau=TAU):
    """Same greedy one-to-one matching as metrics.match_events; returns (unmatched pred idx, unmatched gold idx)."""
    pairs = sorted((abs(p["t"] - (g["t_start"] + g["t_end"]) / 2), i, j)
                   for i, p in enumerate(pred) for j, g in enumerate(gold)
                   if p["event"] == g["event"] and g["t_start"] - tau <= p["t"] <= g["t_end"] + tau)
    up, ug = set(), set()
    for _, i, j in pairs:
        if i not in up and j not in ug:
            up.add(i)
            ug.add(j)
    return [i for i in range(len(pred)) if i not in up], [j for j in range(len(gold)) if j not in ug]


def burst_at(t, bursts):
    return next((b["kind"] for b in bursts if b["t_start"] - PAD <= t <= b["t_end"] + PAD), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--conds", nargs="+", default=["o24", "c24", "u16"])
    a = ap.parse_args()
    R = [json.loads(l) for l in open(a.results)]
    for task in ("box", "colorcups"):
        metas = {}
        idx = os.path.join(cfg.DATA, f"gen_val_{task}_dx", "index.jsonl")
        if not os.path.exists(idx):
            continue
        for l in open(idx):
            m = json.loads(l)
            metas[m["clip_id"]] = m
        for cond in a.conds:
            L = [r for r in R if r["kind"] == "log" and r["task"] == task and r["cond"] == cond and r["clip_id"] in metas]
            if not L:
                continue
            wrong = [r for r in L if not r["correct"]]
            c, kinds, fixed = Counter(), Counter(), 0
            for r in wrong:
                m = metas[r["clip_id"]]
                pred = [dict(e, t=float(e["t"]), event=str(e["event"]).replace(" ", "")) for e in (r["log"] or {}).get("events", [])]
                gold = [dict(e, event=e["event"].replace(" ", "")) for e in m["events"]]
                xp, xg = unmatched(pred, gold)
                inb = [i for i in xp if burst_at(pred[i]["t"], m.get("distractors", []))]
                kinds.update(burst_at(pred[i]["t"], m["distractors"]) for i in inb)
                c["extra"] += bool(xp)
                c["extra_in_burst"] += bool(inb)
                c["miss"] += bool(xg)
                c["only_burst_extras"] += bool(inb) and len(inb) == len(xp) and not xg
                c["n_extra"] += len(xp)
                c["n_extra_burst"] += len(inb)
                c["n_miss"] += len(xg)
                keep = [e for i, e in enumerate(pred) if i not in set(inb)]
                start = (r["log"] or {}).get("start") if task == "colorcups" else initial_state(m)
                if r["log"] and start is not None and str(replay(task, keep, start)[-1]) == m["answer"]:
                    fixed += 1
            n, w = len(L), len(wrong)
            print(f"{task:9} {cond}: n={n} wrong={w}  | wrong clips with: extra {c['extra']}, extra in a burst "
                  f"{c['extra_in_burst']}, miss {c['miss']}, only burst extras {c['only_burst_extras']}")
            print(f"{'':9}      events: {c['n_extra']} extra ({c['n_extra_burst']} in bursts: {dict(kinds)}), "
                  f"{c['n_miss']} missed  | deleting burst extras fixes {fixed}/{w} -> acc "
                  f"{100 * (n - w + fixed) / n:.1f}% (now {100 * (n - w) / n:.1f}%)")


if __name__ == "__main__":
    main()
