"""Freeze a fine-tuned checkpoint: write <ckpt>/FROZEN.json (adapter hashes, prompt version, decoding, parser).

Rollouts and evaluations refuse to mix results from different checkpoints; they identify a checkpoint by this file.

  python -m stc.sft.freeze --ckpt checkpoints/sft_v1
"""
import argparse
import datetime
import hashlib
import json
import os

from stc.experiments.eval_val import MAX_NEW
from stc.model import prompts
from stc.model.runner import MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint folder holding adapter/ (train_lora --out)")
    ap.add_argument("--box-wording", choices=["inout", "enterleave"], default="inout")
    ap.add_argument("--scenes", nargs="+", default=["box", "colorcups"])
    a = ap.parse_args()
    ad = os.path.join(a.ckpt, "adapter")
    sha = {f: hashlib.sha256(open(os.path.join(ad, f), "rb").read()).hexdigest()
           for f in sorted(os.listdir(ad)) if f.endswith((".safetensors", ".pt"))}
    info = {"model": MODEL, "adapter": ad, "sha256": sha, "prompt_version": prompts.PROMPT_VERSION,
            "box_wording": a.box_wording, "scenes": a.scenes,
            "decoding": {"greedy": True, "max_new_tokens": MAX_NEW},
            "parser": "stc/model/parse.py", "frozen_at": datetime.datetime.now().isoformat(timespec="seconds")}
    json.dump(info, open(os.path.join(a.ckpt, "FROZEN.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
