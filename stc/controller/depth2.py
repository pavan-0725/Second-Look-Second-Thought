"""Step 2.3b (depth 2, decided 2026-12-04): verify AFTER change-point search.

Depth 1 (step 2.3) showed that verify rarely helps from h0: the u16 log misses events but has few spurious ones; on
distractor clips the spurious events come in with the searched frames. Here h1 = h0 + search("cp") is rebuilt from
the stored depth-1 records (no model call; checked against the stored outcome), and from h1 every verify candidate
(each logged event, the strongest unexplained change), verify_all (verify every logged event in turn = the fixed
schedule 'verify-all-logged', proposal §7.2), replay and stop are executed. A verify answer depends only on
(clip, t), so verify_all reuses the single verifies' calls; its cost still counts every call.

  python -m stc.controller.depth2 --depth1 results/rollouts_v1_dx.jsonl --adapter checkpoints/sft_v1/adapter
  -> results/rollouts_d2_v1_dx.jsonl  (rollouts_val_v1_dx.jsonl -> rollouts_val_d2_v1_dx.jsonl)
Resumable; refuses a checkpoint or GPU type other than the depth-1 file's.
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import paths as cfg  # noqa: E402

from stc.controller import rollouts as RO  # noqa: E402
from stc.core import actions as A  # noqa: E402
from stc.experiments.eval_val import load_index  # noqa: E402
from stc.model import prompts as P  # noqa: E402
from stc.model.runner import MODEL, Runner  # noqa: E402

HIST_ID = "h1_cp"


class Memo:
    """Runner wrapper: an identical call (same prompt, frames, token limit) runs once; repeats return the stored
    result, latency included, so cost accounting is unchanged."""
    def __init__(self, runner):
        self.runner, self.memo, self.calls = runner, {}, 0

    def __call__(self, content, paths, max_new=24, fake=""):
        key = json.dumps([content, paths, max_new], default=str)
        if key not in self.memo:
            self.calls += 1
            self.memo[key] = self.runner(content, paths, max_new, fake)
        return self.memo[key]


def logged_times(h):
    out = []
    for e in h.events:
        try:
            out.append(round(float(e["t"]), 1))
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(set(out))


def verify_all(runner, h):
    for t in logged_times(h):
        h = A.verify(runner, h, t)
    return h


def h1_from_records(meta, h0rec, srec, wording):
    """h0 + change-point search, rebuilt from the depth-1 hist record and its search('cp') action record."""
    h0 = RO.hist_from_record(meta, h0rec, wording)
    h1 = h0.branch()
    h1.frames = sorted(set(h0.frames) | set(srec["added_frames"] or []))
    h1.log, h1.answer = srec["log_a"], srec["answer_a"]
    h1.steps.append({"type": "search", "arg": "cp", "latency_s": srec["latency_s_added"],
                     "n_input_tokens": srec["n_input_tokens_added"], "gen_tokens": srec["gen_tokens_added"]})
    o = A.outcome(h1)
    if o["A"] != srec["Aa"] or abs(o["E"] - srec["Ea"]) > 1e-6:
        sys.exit(f"{meta['clip_id']}: rebuilt h1 does not reproduce the stored search outcome "
                 f"(A {o['A']} vs {srec['Aa']}, E {o['E']:.4f} vs {srec['Ea']:.4f})")
    return h0, h1


def depth2_clip(meta, h0rec, srec, runner, done, emit, alpha, wording):
    cid = meta["clip_id"]
    h0, h1 = h1_from_records(meta, h0rec, srec, wording)
    o0, o1 = A.outcome(h0), A.outcome(h1)
    if (cid, HIST_ID, "hist", None) not in done:
        done[(cid, HIST_ID, "hist", None)] = emit(meta, {
            "kind": "hist", "hist_id": HIST_ID, "action": "hist", "arg": None, "frames": h1.frames, "log": h1.log,
            "stated": h1.answer, "A_h0": o0["A"], "E_h0": o0["E"], "latency_s_h0": h0rec["latency_s"],
            "search_latency_s": srec["latency_s_added"], **o1})
    memo = Memo(runner)
    cands = [c for c in A.candidates(h1) if c[0] != "search"] + [("verify_all", None)]
    for kind, arg in cands:
        key = (cid, HIST_ID, kind, json.dumps(arg))
        if key in done:
            continue
        h2 = verify_all(memo, h1) if kind == "verify_all" else A.execute(memo, h1, (kind, arg))
        o2 = A.outcome(h2)
        new = h2.steps[len(h1.steps):]
        done[key] = emit(meta, {
            "kind": "action", "hist_id": HIST_ID, "action": kind, "arg": arg,
            "A0": o1["A"], "E0": o1["E"], "Aa": o2["A"], "Ea": o2["E"], "A_h0": o0["A"], "E_h0": o0["E"],
            "delta": alpha * (o2["A"] - o1["A"]) + (1 - alpha) * (o2["E"] - o1["E"]), "alpha": alpha,
            "answer0": h1.answer, "answer_a": h2.answer, "log_a": h2.log,
            "labels": [[s["arg"], s["label"]] for s in new if s["type"] == "verify"],
            "logged_times_h1": logged_times(h1), **RO.cost_added(h1, h2),
            **{k: o2[k] for k in ("f1_tau0.5", "f1_tau1.0", "f1_tau2.0", "ned", "vis_coverage", "abs_err",
                                  "n_frames", "n_logged", "parse_ok")},
            "f1_tau1.0_h1": o1["f1_tau1.0"], "n_logged_h1": o1["n_logged"]})
    return memo.calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth1", required=True, help="depth-1 rollouts (step 2.3)")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--box-wording", choices=["inout", "enterleave"], default="inout")
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    R = [json.loads(l) for l in open(a.depth1)]
    fid = "dry" if a.dry_run else RO.frozen_id(a.adapter)
    if {r["frozen_id"] for r in R} != {fid}:
        sys.exit(f"{a.depth1} comes from checkpoint(s) {sorted({r['frozen_id'] for r in R})}, now {fid}")
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.depth1)),
                                os.path.basename(a.depth1).replace("_v1", "_d2_v1", 1))
    runner = Runner(a.model, a.adapter, a.dry_run)
    gpu = "none" if a.dry_run else RO.gpu_family(runner.torch)
    if {r.get("gpu", gpu) for r in R} != {gpu}:
        sys.exit(f"{a.depth1} was made on {sorted({r.get('gpu') for r in R})}, this job runs on {gpu}")
    done = {}
    if os.path.exists(out):
        for r in map(json.loads, open(out)):
            if r["frozen_id"] != fid or r.get("gpu", gpu) != gpu:
                sys.exit(f"{out} was made with {r['frozen_id']} on {r.get('gpu')}, now {fid} on {gpu}: use a new --out")
            done[(r["clip_id"], r["hist_id"], r["action"], json.dumps(r["arg"]) if r["kind"] == "action" else None)] = r

    H = {r["clip_id"]: r for r in R if r["kind"] == "hist"}
    S = {r["clip_id"]: r for r in R if r["kind"] == "action" and r["action"] == "search" and r["arg"] == "cp"}
    metas = {}
    for split, task in {(r["split"], r["task"]) for r in R}:
        base, suf = (split[:-3], "_dx") if split.endswith("_dx") else (split, "")
        metas.update({m["clip_id"]: m for m in load_index(cfg.data(f"gen_{base}_{task}{suf}", "index.jsonl"))})
    n_new, calls = 0, 0
    with open(out, "a") as fout:
        def emit(meta, rec):
            nonlocal n_new
            src = H[meta["clip_id"]]
            rec = {"clip_id": meta["clip_id"], "task": meta["task"], "split": src["split"], "n_events": len(meta["events"]),
                   "frozen_id": fid, "prompt_version": P.PROMPT_VERSION, "wording": a.box_wording, "gpu": gpu, **rec}
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            n_new += 1
            if n_new % 100 == 0:
                print(f"{n_new} new records (now: {meta['clip_id']})", flush=True)
            return rec
        order = [c for c in H if c in S]            # depth-1 file order: scenes already interleaved
        for cid in order:
            calls += depth2_clip(metas[cid], H[cid], S[cid], runner, done, emit, a.alpha, a.box_wording)
    print(f"done: {len(order)} clips with a change-point search ({len(H) - len(order)} without: nothing unexplained), "
          f"{calls} model calls\nresults: {out}")


if __name__ == "__main__":
    main()
