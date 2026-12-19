"""Step 3.1 analysis (proposal §7, §11): final synthetic results on the TEST split. Tunes nothing: alpha / lambda come
from the step 2.4 controller pickle (extra lambdas, e.g. the cost-saving 0.1 seen on val, are reported next to it).

Every method gets one outcome per clip -- answer correct A, log quality E = 0.5*F1@1 + 0.5*(1 - NED), cost = total
model latency / mean overview latency (the 16-frame overview = 1.0) -- on the same clips:
  baselines      log + replay at u16 u24 r24 c24 o24 (eval_val records)
  fixed          overview only (stop); always search_cp; search_cp -> verify_all
  controller     step 2.4 controller at its lambda (+ --lambdas), alone and followed by verify_all after search_cp
  oracles        best depth-1 action per clip; search_cp -> best depth-2 action (both optimistic: max over outcomes)
  untrained      (--untrained) the base model's direct answers at u16 u24 r24 o24 (eval_val oneshot records); it
                 writes no log, so E and cost are not defined for it (NaN) and it is left out of the figures
  naive          (--naive) the fine-tuned model's direct answers ("naive fine-tuning": same checkpoint, no log, no
                 corrections) at the same conditions, with paired differences against log + replay and the corrections
Per scene and pooled: the method table (accuracy with 95% CI, E, cost, fix / harm vs the overview), paired
differences, the 2x2 attribution at the overview (all events visible? x correct?) with the share of each bucket
each method gets right, and accuracy by #events. --json writes everything for plots.py.

  python -m stc.experiments.analyze_test --rollouts results/rollouts_test_v1_dx.jsonl \
      --depth2 results/rollouts_test_d2_v1_dx.jsonl --baselines results/test_sft_v1_dx.jsonl \
      --controller checkpoints/controller_v1_dx.pkl --lambdas 0.1 --json results/test_summary_v1_dx.json
"""
import argparse
import json
import pickle
from collections import defaultdict

import numpy as np

from stc.controller import train as TR
from stc.core.metrics import paired_bootstrap, rescue_bare_answers

BASE_CONDS = ("u16", "u24", "r24", "c24", "o24")
UNTRAINED_CONDS = ("u16", "u24", "r24", "o24")
BINS = ((3, 4), (5, 6), (7, 8))


def jsonl(p):
    return [json.loads(l) for l in open(p)]


def build(a):
    """-> methods {name: {clip_id: {A, E, cost, A0}}}, clip info {clip_id: {task, n_events, covered0}}."""
    R1, R2, RB = jsonl(a.rollouts), jsonl(a.depth2), jsonl(a.baselines)
    H0 = {r["clip_id"]: r for r in R1 if r["kind"] == "hist"}
    norm = float(np.mean([h["latency_s"] for h in H0.values()])) or 1.0
    S = {r["clip_id"]: r for r in R1 if r["kind"] == "action" and r["action"] == "search" and r["arg"] == "cp"}
    D2 = defaultdict(dict)
    for r in R2:
        if r["kind"] == "action":
            D2[r["clip_id"]][(r["action"], json.dumps(r["arg"]))] = r
    info = {c: {"task": h["task"], "n_events": h["n_events"], "covered0": h["vis_coverage"] == 1.0} for c, h in H0.items()}

    def out(c, A, E, lat):
        return {"A": int(A), "E": float(E), "cost": 1.0 + lat / norm, "A0": int(H0[c]["A"])}

    def cp_then(c, d2key):
        if c not in S:                                     # nothing unexplained at h0: search_cp was no candidate
            return out(c, H0[c]["A"], H0[c]["E"], 0.0)
        s = S[c]
        r = D2.get(c, {}).get(d2key) if d2key else None
        if d2key and d2key != "best" and r is None:
            raise SystemExit(f"{c}: no depth-2 record {d2key} (run depth2 on these rollouts)")
        if d2key == "best":
            r = max(D2[c].values(), key=lambda x: (x["delta"], x["action"] == "stop"))
        if r is None:
            return out(c, s["Aa"], s["Ea"], s["latency_s_added"])
        return out(c, r["Aa"], r["Ea"], s["latency_s_added"] + r["latency_s_added"])

    M = {}
    # The baselines ran as a separate job; the same u16 call can be slower or faster there (step 3.1: 1.5x slower),
    # so baseline costs use the baseline job's own u16 latency as the unit (u16 log + replay = the overview = 1.0).
    u16 = [r["latency_s"] for r in RB if r["kind"] == "log" and r["cond"] == "u16" and r["clip_id"] in H0]
    bnorm = (float(np.mean(u16)) if u16 else 0.0) or norm     # dry runs: latency 0 -> the overview unit
    for cond in BASE_CONDS:
        L = {r["clip_id"]: r for r in RB if r["kind"] == "log" and r["cond"] == cond and r["clip_id"] in H0}
        if L:
            M[f"{cond} log+replay"] = {c: {"A": int(r["correct"]), "E": 0.5 * r["f1_tau1.0"] + 0.5 * (1 - r["ned"]),
                                           "cost": r["latency_s"] / bnorm, "A0": int(H0[c]["A"])} for c, r in L.items()}
    # direct answers: no log, so no E; a different job, so no cost. untrained = base model; naive = the fine-tuned
    # model answering directly ("naive fine-tuning": same checkpoint, no log, no corrections).
    for path, who in ((a.untrained, "untrained"), (a.naive, "fine-tuned")):
        if not path:
            continue
        RU = rescue_bare_answers(jsonl(path))
        for cond in UNTRAINED_CONDS:
            L = {r["clip_id"]: r for r in RU if r["kind"] == "oneshot" and r["cond"] == cond and r["clip_id"] in H0}
            if L:
                M[f"{who} {cond} direct answer"] = {c: {"A": int(r["correct"]), "E": float("nan"),
                                                       "cost": float("nan"), "A0": int(H0[c]["A"])}
                                                   for c, r in L.items()}
    if a.c24verify:                                   # step 3.5d: c24 log, then verify every logged event
        RC = {r["clip_id"]: r for r in jsonl(a.c24verify) if r["clip_id"] in H0}
        if RC:
            M["c24 -> verify_all"] = {c: {"A": int(r["A"]), "E": r["E"], "cost": r["latency_s"] / bnorm,
                                         "A0": int(H0[c]["A"])} for c, r in RC.items()}
            base = M.get("c24 log+replay", {})
            agree = [int(r["A_c24"]) == base[c]["A"] for c, r in RC.items() if c in base]
            if agree:
                print(f"sanity: c24 log in c24 -> verify_all agrees with the c24 baseline on {100 * np.mean(agree):.1f}% of clips")
    ids = sorted(H0)
    M["overview only (stop)"] = {c: out(c, H0[c]["A"], H0[c]["E"], 0.0) for c in ids}
    M["always search_cp"] = {c: cp_then(c, None) for c in ids}
    M["search_cp -> verify_all"] = {c: cp_then(c, ("verify_all", "null")) for c in ids}
    if a.controller:
        ctrl = pickle.load(open(a.controller, "rb"))
        clips = TR.load(a.rollouts, a.index_root)
        TR.predict(ctrl["model"], clips)
        for lam in [ctrl["lambda"]] + [l for l in a.lambdas if l != ctrl["lambda"]]:
            tag = f"controller (lambda {lam}{', chosen' if lam == ctrl['lambda'] else ''})"
            picks = {c: TR.choose(rs, ctrl["cost"], lam) for c, (_, rs) in clips.items()}
            M[tag] = {c: out(c, p["Aa"], p["Ea"], p["latency_s_added"]) for c, p in picks.items()}
            M[tag + " -> verify_all"] = {c: (cp_then(c, ("verify_all", "null")) if p["type"] == "search_cp"
                                             else M[tag][c]) for c, p in picks.items()}
    by = defaultdict(list)
    for r in R1:
        if r["kind"] == "action":
            by[r["clip_id"]].append(r)
    M["oracle: best depth-1 action"] = {
        c: out(c, b["Aa"], b["Ea"], b["latency_s_added"])
        for c, b in ((c, max(rs, key=lambda x: (x["delta"], x["action"] == "stop"))) for c, rs in by.items())}
    M["oracle: search_cp -> best depth-2"] = {c: cp_then(c, "best") if c in D2 else cp_then(c, None) for c in ids}
    return M, info, (norm, bnorm)


def short(k):
    """Column label: 'search_cp', 'search_cp+verify', 'controller+verify', 'c24', ..."""
    k = k.replace("always ", "").replace(" log+replay", "").replace(" -> verify_all", "+verify")
    return "controller+verify" if k.startswith("controller") and k.endswith("+verify") else k


def stats(xs):
    A = np.array([x["A"] for x in xs])
    A0 = np.array([x["A0"] for x in xs])
    m, lo, hi = paired_bootstrap(A, np.zeros(len(A)))
    return {"n": len(xs), "acc": m, "lo": lo, "hi": hi, "E": float(np.mean([x["E"] for x in xs])),
            "cost": float(np.mean([x["cost"] for x in xs])),
            "fix": 100 * float(A[A0 == 0].mean()) if (A0 == 0).any() else float("nan"),
            "harm": 100 * float(1 - A[A0 == 1].mean()) if (A0 == 1).any() else float("nan")}


def report(M, info, scene, out):
    ids = sorted(c for c in info if scene == "both" or info[c]["task"] == scene)
    M = {k: v for k, v in M.items() if all(c in v for c in ids)}
    print(f"\n=== {scene}: {len(ids)} test clips ===")
    print(f"  {'method':48} {'acc% [95% CI]':>20} {'E':>6} {'cost':>5} {'fix%':>6} {'harm%':>6}")
    res = {}
    for k, v in M.items():
        s = res[k] = stats([v[c] for c in ids])
        print(f"  {k:48} {s['acc']:5.1f} [{s['lo']:5.1f}, {s['hi']:5.1f}] {s['E']:6.3f} {s['cost']:5.2f} "
              f"{s['fix']:6.1f} {s['harm']:6.1f}")
    ctrl = next((k for k in M if k.startswith("controller") and "chosen" in k and "verify_all" not in k), None)
    pairs = [("o24 log+replay", "r24 log+replay"), ("c24 log+replay", "r24 log+replay"),
             ("o24 log+replay", "c24 log+replay"), ("search_cp -> verify_all", "always search_cp"),
             ("always search_cp", "c24 log+replay"), ("search_cp -> verify_all", "c24 log+replay")]
    if ctrl:
        pairs += [(ctrl, "always search_cp"), (ctrl + " -> verify_all", "always search_cp"),
                  (ctrl + " -> verify_all", "search_cp -> verify_all"), (ctrl + " -> verify_all", "c24 log+replay")]
    unt = "untrained u16 direct answer"
    pairs += [("u16 log+replay", unt), ("search_cp -> verify_all", unt), ("o24 log+replay", "untrained o24 direct answer")]
    if ctrl:
        pairs += [(ctrl, unt)]
    pairs += [("c24 -> verify_all", "c24 log+replay"), ("search_cp -> verify_all", "c24 -> verify_all")]
    nai = "fine-tuned u16 direct answer"           # naive fine-tuning vs our approach, same checkpoint
    pairs += [("c24 -> verify_all", nai)]
    pairs += [("u16 log+replay", nai), ("search_cp -> verify_all", nai), ("o24 log+replay", "fine-tuned o24 direct answer")]
    if ctrl:
        pairs += [(ctrl, nai), (ctrl + " -> verify_all", nai)]
    print("  paired accuracy differences (points, 95% CI):")
    diffs = []
    for x, y in pairs:
        if x in M and y in M:
            m, lo, hi = paired_bootstrap([M[x][c]["A"] for c in ids], [M[y][c]["A"] for c in ids])
            diffs.append({"a": x, "b": y, "diff": m, "lo": lo, "hi": hi})
            print(f"    {x}  -  {y}: {m:+.1f} [{lo:+.1f}, {hi:+.1f}]{'  *' if lo > 0 or hi < 0 else ''}")
    show = [k for k in ("always search_cp", "search_cp -> verify_all", "c24 -> verify_all", ctrl and ctrl + " -> verify_all",
                        "c24 log+replay", "r24 log+replay", "o24 log+replay") if k in M]
    print("  2x2 at the 16-frame overview (all events visible? x correct?): clips, then % right after each method")
    buckets = {}
    for cov in (True, False):
        for ok in (True, False):
            b = [c for c in ids if info[c]["covered0"] == cov and M["overview only (stop)"][c]["A"] == ok]
            name = f"{'covered' if cov else 'uncovered'} & {'correct' if ok else 'wrong'}"
            buckets[name] = {"n": len(b), **{k: 100 * float(np.mean([M[k][c]["A"] for c in b])) if b else None
                                              for k in show}}
            print(f"    {name:21} {len(b):4d}  " + "  ".join(f"{short(k)}: {buckets[name][k]:.0f}" for k in show if b))
    print("  accuracy by #events:")
    bins = {}
    for lo_, hi_ in BINS:
        b = [c for c in ids if lo_ <= info[c]["n_events"] <= hi_]
        bins[f"{lo_}-{hi_}"] = {"n": len(b), **{k: 100 * float(np.mean([M[k][c]["A"] for c in b])) if b else None
                                                for k in show}}
        if b:
            print(f"    {lo_}-{hi_} events (n={len(b):3d}): " + "  ".join(f"{short(k)}: {bins[f'{lo_}-{hi_}'][k]:.0f}"
                                                                     for k in show))
    out[scene] = {"methods": res, "diffs": diffs, "buckets": buckets, "by_events": bins}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True, help="depth-1 test rollouts")
    ap.add_argument("--depth2", required=True, help="depth-2 test rollouts")
    ap.add_argument("--baselines", required=True, help="eval_val log records on the same test clips")
    ap.add_argument("--controller", default=None, help="step 2.4 pickle")
    ap.add_argument("--lambdas", nargs="*", type=float, default=[], help="extra lambdas next to the chosen one")
    ap.add_argument("--untrained", default=None, help="eval_val oneshot records of the base model on the same clips")
    ap.add_argument("--c24verify", default=None, help="c24_verify.py records (step 3.5d)")
    ap.add_argument("--naive", default=None, help="eval_val oneshot records of the fine-tuned model (direct answers)")
    ap.add_argument("--index-root", default=None)
    ap.add_argument("--json", default=None, help="write all numbers here (for plots.py)")
    a = ap.parse_args()
    M, info, (norm, bnorm) = build(a)
    R1 = jsonl(a.rollouts)
    print(f"test split: {len(info)} clips, checkpoint {R1[0]['frozen_id']}, GPU {R1[0].get('gpu')}; "
          f"cost unit = mean overview latency {norm:.2f} s (baselines: their own u16, {bnorm:.2f} s)")
    if "u16 log+replay" in M:      # same frames, prompt and greedy decoding as h0: should agree
        u = M["u16 log+replay"]
        agree = np.mean([u[c]["A"] == M["overview only (stop)"][c]["A"] for c in u])
        print(f"sanity: u16 baseline and rollout overview agree on correctness for {100 * agree:.1f}% of clips")
    out = {"norm_latency_s": norm, "baseline_norm_latency_s": bnorm, "frozen_id": R1[0]["frozen_id"], "gpu": R1[0].get("gpu")}
    for scene in ("box", "colorcups", "both"):
        if scene == "both" or any(v["task"] == scene for v in info.values()):
            report(M, info, scene, out)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
