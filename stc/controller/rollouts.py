"""Step 2.3 (proposal §11, §5.6): rollouts -- from the overview history h0 of each clip, execute EVERY candidate
action (stc/core/actions.candidates) and record how much it changes answer correctness A and log quality E.

One JSONL ($RESULTS_ROOT/rollouts_v1<suffix>.jsonl; with --split val: rollouts_val_v1<suffix>.jsonl, used by
step 2.4 to tune alpha / lambda and to evaluate the depth-1 controller exactly), appended and resumable:
  {"kind": "hist", "hist_id": "h0", ...}     one per clip: h0's frames, log, stated answer, outcome, cost
  {"kind": "action", "action": "verify", "arg": 7.9, "A0", "E0", "Aa", "Ea", "delta", ...}  one per candidate
A0/E0/Aa/Ea are stored raw so alpha can be re-weighted in step 2.4; delta uses --alpha (default 0.3).
Controller features are computed in step 2.4 from these records (+ the clip's change.npy), so feature changes
never need a GPU re-run. Depth 1 only (poster scope: <= 1 corrective action).
Every record carries the frozen checkpoint's id; resuming with a different checkpoint is refused (§9 inv. 4).

  python -m stc.controller.rollouts --adapter checkpoints/sft_v1/adapter --suffix _dx --limit 375
  python -m stc.controller.rollouts --dry-run --split val --limit 3 --out /tmp/r.jsonl
"""
import argparse
import json
import os
import re
import sys
import zlib

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import paths as cfg  # noqa: E402
import pilot_run as s0  # noqa: E402

from stc.core import actions as A  # noqa: E402
from stc.experiments.eval_val import load_index  # noqa: E402
from stc.model import prompts as P  # noqa: E402
from stc.model.runner import MODEL, Runner  # noqa: E402

N_OVERVIEW = 16


def frozen_id(adapter):
    """Short id of the frozen checkpoint (crc of FROZEN.json's adapter hashes); 'dry' / 'base' without one."""
    if adapter is None:
        return "base"
    f = os.path.join(os.path.dirname(os.path.abspath(adapter)), "FROZEN.json")
    if not os.path.exists(f):
        sys.exit(f"no {f}: freeze the checkpoint first (step 1.7)")
    sha = json.load(open(f))["sha256"]
    return f"{zlib.crc32(json.dumps(sha, sort_keys=True).encode()):08x}"


def gpu_family(torch):
    """'A100' / 'L4' / ... (the memory variant does not matter, the GPU type does: latencies are labels)."""
    if not torch.cuda.is_available():
        return "cpu"
    name = torch.cuda.get_device_name(0)
    return next((f for f in ("A100", "H100", "L40S", "L4", "V100") if f in re.split(r"[\s-]+", name)), name)


def hist_from_record(meta, r, wording):
    """Rebuild h0 from its stored record (resume without repeating the overview call)."""
    step = {"type": "overview", **{k: r[k] for k in ("latency_s", "n_input_tokens", "gen_tokens")}}
    return A.History(meta, r["frames"], r["log"], r["stated"], [step], wording)


def cost_added(h0, h1):
    c0, c1 = h0.cost(), h1.cost()
    return {k + "_added": c1[k] - c0[k] for k in c0}


def rollout_clip(meta, runner, done, emit, alpha, wording):
    cid = meta["clip_id"]
    if (cid, "h0", "hist", None) in done:
        h0 = hist_from_record(meta, done[(cid, "h0", "hist", None)], wording)
    else:
        h0 = A.overview(runner, meta, s0.uniform(meta["n_frames"], N_OVERVIEW), wording)
        o0 = A.outcome(h0)
        st = h0.steps[0]
        rec = {"kind": "hist", "hist_id": "h0", "action": "hist", "arg": None, "frames": h0.frames, "log": h0.log,
               "stated": h0.answer, "replayed": A.replayed_answer(h0.task, h0.events, h0.start) if h0.log else None,
               "raw": st["raw"], "parse_how": st["parse_how"], **o0}
        done[(cid, "h0", "hist", None)] = emit(meta, rec)
    o0 = A.outcome(h0)
    for kind, arg in A.candidates(h0):
        key = (cid, "h0", kind, json.dumps(arg))
        if key in done:
            continue
        h1 = A.execute(runner, h0, (kind, arg))
        o1 = A.outcome(h1)
        last = h1.steps[-1] if len(h1.steps) > len(h0.steps) else {}
        delta = alpha * (o1["A"] - o0["A"]) + (1 - alpha) * (o1["E"] - o0["E"])
        rec = {"kind": "action", "hist_id": "h0", "action": kind, "arg": arg,
               "A0": o0["A"], "E0": o0["E"], "Aa": o1["A"], "Ea": o1["E"], "delta": delta, "alpha": alpha,
               "answer0": h0.answer, "answer_a": h1.answer, "log_a": h1.log,
               "added_frames": last.get("added_frames"), "window": last.get("window"), "label": last.get("label"),
               "raw": last.get("raw"), **cost_added(h0, h1),
               **{k: o1[k] for k in ("f1_tau0.5", "f1_tau1.0", "f1_tau2.0", "ned", "vis_coverage", "abs_err",
                                     "n_frames", "n_logged", "parse_ok")}}
        done[key] = emit(meta, rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="frozen LoRA adapter dir (its parent holds FROZEN.json)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--scenes", nargs="+", default=["box", "colorcups"])
    ap.add_argument("--box-wording", choices=["inout", "enterleave"], default="inout")
    ap.add_argument("--split", default="rollout")
    ap.add_argument("--suffix", default="", help="'_dx' = distractor version of the split")
    ap.add_argument("--limit", type=int, default=None, help="clips per scene")
    ap.add_argument("--alpha", type=float, default=0.3, help="delta = alpha*dA + (1-alpha)*dE (proposal §5.6)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    fid = "dry" if a.dry_run else frozen_id(a.adapter)
    name = "rollouts_v1" if a.split == "rollout" else f"rollouts_{a.split}_v1"      # val: step 2.4 tuning only
    out = a.out or os.path.join(os.environ.get("RESULTS_ROOT", os.path.join(REPO, "results")),
                                f"{name}{a.suffix}.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    runner = Runner(a.model, a.adapter, a.dry_run)
    gpu = "none" if a.dry_run else gpu_family(runner.torch)
    done = {}
    if os.path.exists(out):
        for r in map(json.loads, open(out)):
            if r["frozen_id"] != fid:
                sys.exit(f"{out} was made with checkpoint {r['frozen_id']}, now {fid}: use a new --out")
            if r.get("gpu", gpu) != gpu:     # latency is part of the label (cost): one GPU type per file
                sys.exit(f"{out} was made on {r['gpu']}, this job runs on {gpu}: use that GPU type or a new --out")
            done[(r["clip_id"], r["hist_id"], r["action"], json.dumps(r["arg"]) if r["kind"] == "action" else None)] = r
    n_new = 0
    with open(out, "a") as fout:
        def emit(meta, rec):
            nonlocal n_new
            rec = {"clip_id": meta["clip_id"], "task": meta["task"], "split": a.split + a.suffix,
                   "n_events": len(meta["events"]), "frozen_id": fid, "prompt_version": P.PROMPT_VERSION,
                   "wording": a.box_wording, "gpu": gpu, **rec}
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            n_new += 1
            if n_new % 100 == 0:
                print(f"{n_new} new records (now: {meta['clip_id']})", flush=True)
            return rec
        per_scene = [load_index(cfg.data(f"gen_{a.split}_{s}{a.suffix}", "index.jsonl"))[: a.limit] for s in a.scenes]
        for k in range(max(map(len, per_scene))):         # scenes interleaved: a run stopped early stays balanced
            for metas in per_scene:
                if k < len(metas):
                    rollout_clip(metas[k], runner, done, emit, a.alpha, a.box_wording)
        print(f"done: {', '.join(f'{s} {len(m)}' for s, m in zip(a.scenes, per_scene))} clips", flush=True)
    print(f"results: {out}")


if __name__ == "__main__":
    main()
