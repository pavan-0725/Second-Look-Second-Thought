"""Step 2.4 (proposal §5.7, §11): train the controller on rollout-split rollouts, tune alpha and lambda on val
rollouts, compare with fixed depth-1 policies and the best-action oracle on the same val clips.

Controller: a regressor predicts delta(h0, a) = alpha*dA + (1-alpha)*dE for every non-stop candidate; it picks
argmax_a [pred(a) - lambda * C(a)] and stops if no candidate scores > 0. C(a) = mean added latency of the action
type on the training rollouts / mean latency of the overview call (calls when latency is 0, i.e. dry runs).
With depth 1 and greedy decoding, the val rollouts hold the exact outcome of every possible choice, so the
controller is evaluated on val without new model calls.

Selection rule (proposed 2026-12-03): (alpha, lambda) with the highest val accuracy; among settings within 0.5
points of it, the cheapest. Val numbers are therefore optimistic: final numbers come from the test split (step 3.1).

  python -m stc.controller.train --train results/rollouts_v1_dx.jsonl --val results/rollouts_val_v1_dx.jsonl \
      --out checkpoints/controller_v1_dx.pkl
"""
import argparse
import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import paths as cfg  # noqa: E402

from stc.controller import features as FT  # noqa: E402
from stc.core.metrics import paired_bootstrap  # noqa: E402
from stc.experiments.eval_val import load_index  # noqa: E402

ALPHAS = [0.2, 0.3, 0.5, 1.0]
LAMBDAS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
TIE_PTS = 0.5


def load(path, index_root=None):
    """Rollout records -> per clip: (h0 record, [action rows with features 'x' and type 'type'])."""
    R = [json.loads(l) for l in open(path)]
    metas = {}
    for split, task in {(r["split"], r["task"]) for r in R}:
        base, suf = (split[:-3], "_dx") if split.endswith("_dx") else (split, "")
        folder = f"gen_{base}_{task}{suf}"
        idx = os.path.join(index_root, folder, "index.jsonl") if index_root else cfg.data(folder, "index.jsonl")
        metas.update({m["clip_id"]: m for m in load_index(idx)})
    H = {r["clip_id"]: r for r in R if r["kind"] == "hist"}
    clips = defaultdict(list)
    for r in R:
        if r["kind"] == "action" and r["clip_id"] in H:
            clips[r["clip_id"]].append(r)
    out = {}
    for cid, rows in clips.items():
        meta, h0 = metas[cid], H[cid]
        hf = FT.history_features(meta, h0)
        for r in rows:
            r["x"], r["type"] = FT.action_features(meta, h0, r, hf)
        out[cid] = (h0, rows)
    return out


def target(r, alpha):
    return alpha * (r["Aa"] - r["A0"]) + (1 - alpha) * (r["Ea"] - r["E0"])


def cost_table(clips):
    """Normalized cost per action type (proposal §5.6): added latency / overview latency."""
    h0_lat = np.mean([h["latency_s"] for h, _ in clips.values()])
    key = "latency_s_added" if h0_lat > 0 else "calls_added"
    norm = h0_lat if h0_lat > 0 else 1.0
    by = defaultdict(list)
    for _, rows in clips.values():
        for r in rows:
            by[r["type"]].append(r[key])
    return {t: float(np.mean(v)) / norm for t, v in by.items()}, key


def fit(clips, alpha):
    rows = [r for _, rs in clips.values() for r in rs if r["type"] != "stop"]
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0)
    model.fit(np.array([r["x"] for r in rows]), np.array([target(r, alpha) for r in rows]))
    return model


def predict(model, clips):
    for _, rows in clips.values():
        X = np.array([r["x"] for r in rows])
        p = model.predict(X)
        for r, v in zip(rows, p):
            r["pred"] = 0.0 if r["type"] == "stop" else float(v)


def choose(rows, C, lam):
    stop = next(r for r in rows if r["type"] == "stop")
    best = max((r for r in rows if r["type"] != "stop"), key=lambda r: r["pred"] - lam * C[r["type"]], default=None)
    return best if best is not None and best["pred"] - lam * C[best["type"]] > 0 else stop


def summary(picks, C):
    A0 = np.array([r["A0"] for r in picks])
    Aa = np.array([r["Aa"] for r in picks])
    return {"n": len(picks), "acc": 100 * Aa.mean(), "E": float(np.mean([r["Ea"] for r in picks])),
            "cost": float(np.mean([C.get(r["type"], 0.0) for r in picks])),
            "fix": 100 * float(Aa[A0 == 0].mean()) if (A0 == 0).any() else float("nan"),
            "harm": 100 * float(1 - Aa[A0 == 1].mean()) if (A0 == 1).any() else float("nan"),
            "stop%": 100 * float(np.mean([r["type"] == "stop" for r in picks]))}


def fixed_policies(clips, alpha):
    def first(rows, t):
        return next((r for r in rows if r["type"] == t), None) or next(r for r in rows if r["type"] == "stop")
    pol = {f"always {t}": (lambda rows, t=t: first(rows, t)) for t in FT.TYPES}
    pol["oracle (best delta)"] = lambda rows: max(rows, key=lambda r: (target(r, alpha), r["type"] == "stop"))
    return pol


def line(name, s):
    return (f"  {name:24} acc {s['acc']:5.1f}%  E {s['E']:.3f}  cost {s['cost']:.2f}  fix {s['fix']:5.1f}%  "
            f"harm {s['harm']:5.1f}%  stop {s['stop%']:5.1f}%  n={s['n']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True, help="controller pickle")
    ap.add_argument("--alphas", nargs="+", type=float, default=ALPHAS)
    ap.add_argument("--lambdas", nargs="+", type=float, default=LAMBDAS)
    ap.add_argument("--index-root", default=None, help="folder with gen_<split>_<scene>[_dx]/ (default $DATA_ROOT)")
    a = ap.parse_args()

    tr, va = load(a.train, a.index_root), load(a.val, a.index_root)
    fids = {h["frozen_id"] for h, _ in list(tr.values()) + list(va.values())}
    if len(fids) != 1:
        sys.exit(f"train and val rollouts come from different checkpoints: {fids}")
    gpus = {h.get("gpu") for h, _ in list(tr.values()) + list(va.values())}
    if len(gpus) != 1:
        sys.exit(f"train and val rollouts come from different GPU types: {gpus} (latency costs are not comparable)")
    C, ckey = cost_table(tr)
    print(f"train {len(tr)} clips, val {len(va)} clips; cost unit = {ckey} / overview; C = "
          + ", ".join(f"{t} {c:.2f}" for t, c in sorted(C.items())))

    grid, models = [], {}
    for alpha in a.alphas:
        models[alpha] = m = fit(tr, alpha)
        predict(m, va)
        rows = [r for _, rs in va.values() for r in rs if r["type"] != "stop"]
        corr = np.corrcoef([r["pred"] for r in rows], [target(r, alpha) for r in rows])[0, 1]
        print(f"\nalpha {alpha}: val corr(pred, delta) = {corr:.3f}")
        for lam in a.lambdas:
            picks = [choose(rs, C, lam) for _, rs in va.values()]
            s = summary(picks, C)
            grid.append({"alpha": alpha, "lambda": lam, **s})
            print(line(f"lambda {lam}", s))
    best_acc = max(g["acc"] for g in grid)
    pick = min((g for g in grid if g["acc"] >= best_acc - TIE_PTS), key=lambda g: (g["cost"], -g["acc"]))
    alpha, lam = pick["alpha"], pick["lambda"]
    print(f"\nCHOSEN (highest val acc, cheapest within {TIE_PTS} pts): alpha {alpha}, lambda {lam}")

    predict(models[alpha], va)
    for task in ("box", "colorcups"):
        V = {c: v for c, v in va.items() if v[0]["task"] == task}
        if not V:
            continue
        print(f"\n=== val {task} ({len(V)} clips): controller vs depth-1 policies on the same clips ===")
        ctrl = {c: choose(rs, C, lam) for c, (_, rs) in V.items()}
        print(line("controller", summary(list(ctrl.values()), C)))
        pols = fixed_policies(V, alpha)
        res = {}
        for name, f in pols.items():
            res[name] = {c: f(rs) for c, (_, rs) in V.items()}
            print(line(name, summary(list(res[name].values()), C)))
        ids = sorted(V)
        orc = res["oracle (best delta)"]
        print(f"  controller picks the oracle's action type in "
              f"{100 * np.mean([ctrl[i]['type'] == orc[i]['type'] for i in ids]):.1f}% of clips")
        print("  paired accuracy differences, controller - policy (points, 95% CI):")
        for name in ("always stop", "always replay", "always search_cp", "always search_window"):
            m, lo, hi = paired_bootstrap([ctrl[i]["Aa"] for i in ids], [res[name][i]["Aa"] for i in ids])
            print(f"    vs {name:22} {m:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump({"model": models[alpha], "alpha": alpha, "lambda": lam, "cost": C, "cost_unit": ckey,
                     "features": FT.NAMES, "frozen_id": fids.pop(), "train": a.train, "val": a.val}, f)
    with open(os.path.splitext(a.out)[0] + "_val_grid.json", "w") as f:
        json.dump(grid, f, indent=1)
    print(f"\nsaved {a.out} (+ _val_grid.json: the lambda curve per alpha)")


if __name__ == "__main__":
    main()
