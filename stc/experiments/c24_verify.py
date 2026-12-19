"""Step 3.5d: c24 -> verify all, the matched-cost version of the two-step repair (one log call instead of two).

Per test clip: the c24 log (u16 + 8 change-point frames, exactly eval_val's 'log' condition c24: same frames, prompt
and greedy decoding, so its answer must match the step 3.1 c24 baseline), then verify every logged event in turn
(depth2.verify_all). Cost = c24 log latency + every verify call. Resumable, append-only.

  python -m stc.experiments.c24_verify --adapter checkpoints/sft_v1/adapter --suffix _dx --limit 100
  -> $RESULTS_ROOT/test_c24_verify_dx.jsonl   (analyze_test.py --c24verify)
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import paths as cfg  # noqa: E402

from stc.controller import rollouts as RO  # noqa: E402
from stc.controller.depth2 import Memo, verify_all  # noqa: E402
from stc.core import actions as A  # noqa: E402
from stc.core import sampling  # noqa: E402
from stc.experiments.eval_val import load_index, rng_for  # noqa: E402
from stc.model.runner import MODEL, Runner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--scenes", nargs="+", default=["box", "colorcups"])
    ap.add_argument("--box-wording", choices=["inout", "enterleave"], default="inout")
    ap.add_argument("--split", default="test")
    ap.add_argument("--suffix", default="_dx")
    ap.add_argument("--limit", type=int, default=100, help="clips per scene")
    ap.add_argument("--seed", type=int, default=0, help="eval_val's seed (frame selection)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join(os.environ.get("RESULTS_ROOT", os.path.join(REPO, "results")),
                                f"test_c24_verify{a.suffix}.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fid = "dry" if a.dry_run else RO.frozen_id(a.adapter)
    done = set()
    if os.path.exists(out):
        for r in map(json.loads, open(out)):
            if r["frozen_id"] != fid:
                sys.exit(f"{out} was made with checkpoint {r['frozen_id']}, now {fid}: use a new --out")
            done.add(r["clip_id"])
    runner = Runner(a.model, a.adapter, a.dry_run)
    gpu = "none" if a.dry_run else RO.gpu_family(runner.torch)
    n = 0
    with open(out, "a") as f:
        for scene in a.scenes:
            for meta in load_index(cfg.data(f"gen_{a.split}_{scene}{a.suffix}", "index.jsonl"))[: a.limit]:
                if meta["clip_id"] in done:
                    continue
                frames = sampling.select("c24", meta, rng_for(a.seed, meta["clip_id"], "c24"))
                h0 = A.overview(runner, meta, frames, a.box_wording)
                o0 = A.outcome(h0)
                memo = Memo(runner)
                h = verify_all(memo, h0)
                o = A.outcome(h)
                ver = [s for s in h.steps[len(h0.steps):] if s["type"] == "verify"]
                f.write(json.dumps({
                    "clip_id": meta["clip_id"], "task": meta["task"], "frozen_id": fid, "gpu": gpu,
                    "frames": h0.frames, "A_c24": o0["A"], "E_c24": o0["E"], "A": o["A"], "E": o["E"],
                    "latency_log_s": h0.steps[0]["latency_s"],
                    "latency_s": h0.steps[0]["latency_s"] + sum(s["latency_s"] for s in ver),
                    "n_verify": len(ver), "verify_calls": memo.calls, "log_c24": h0.log, "log": h.log,
                    "labels": [[s["arg"], s["label"]] for s in ver], "answer": h.answer,
                    "n_logged_c24": o0["n_logged"], "n_logged": o["n_logged"],
                    "f1_tau1.0_c24": o0["f1_tau1.0"], "f1_tau1.0": o["f1_tau1.0"]}) + "\n")
                f.flush()
                n += 1
    print(f"{n} new clips -> {out}")


if __name__ == "__main__":
    main()
