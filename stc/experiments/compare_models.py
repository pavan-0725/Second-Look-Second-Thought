"""Final-report table across backbones: naive fine-tuning vs our approach, synthetic test and VSTAT.

Reads, per model, <results>/test_summary_v2_dx.json (run_stepM.sh analyze) and the VSTAT direct-answer files
(options shuffled). Qwen3-VL-2B's results are in <results>/, the others in <results>/<model>/.

  python -m stc.experiments.compare_models --results $WORK/results/a100 [--latex]
"""
import argparse
import json
import os

MODELS = [("qwen3vl2b", "Qwen3-VL-2B", ""), ("molmo2_4b", "Molmo2-4B", "molmo2_4b"),
          ("llavaov7b", "LLaVA-OV-7B", "llavaov7b")]
ROWS = [  # (label, method name in test_summary, group)
    ("untrained, direct answer", "untrained u16 direct answer", "no fine-tuning"),
    ("fine-tuned, direct answer", "fine-tuned u16 direct answer", "naive fine-tuning"),
    ("fine-tuned, log + replay (u16)", "u16 log+replay", "ours"),
    ("change-point frames (c24)", "c24 log+replay", "ours"),
    ("search -> verify all", "search_cp -> verify_all", "ours"),
    ("c24 -> verify all (matched cost)", "c24 -> verify_all", "ours"),
    ("controller", "controller*", "ours"),
    ("controller -> verify all", "controller* -> verify_all", "ours"),
    ("oracle frames (o24)", "o24 log+replay", "upper bound"),
]


def find(methods, name):
    if "*" not in name:
        return methods.get(name)
    head, tail = name.split("*")
    for k, v in methods.items():
        if k.startswith(head) and "chosen" in k and k.endswith(tail) and (tail or "verify_all" not in k):
            return v
    return None


def vstat_score(path):
    if not os.path.exists(path):
        return None
    rs = [json.loads(l) for l in open(path)]
    rs = [r for r in rs if r.get("order", "random") == "random"]
    return 100 * sum(r["score"] for r in rs) / len(rs) if rs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--scene", default="both", choices=["both", "box", "colorcups"])
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    cols, synth, vst = [], {}, {}
    for key, label, sub in MODELS:
        d = os.path.join(a.results, sub)
        f = os.path.join(d, "test_summary_v2_dx.json")
        if not os.path.exists(f):
            print(f"(missing {f})")
            continue
        cols.append(label)
        synth[label] = json.load(open(f))[a.scene]["methods"]
        vst[label] = {k: (vstat_score(os.path.join(d, f"vstat_base{k}.jsonl")), vstat_score(os.path.join(d, f"vstat_sft_v1{k}.jsonl")))
                      for k in ("", "_k32", "_k64")}
    fmt = lambda v: "--" if v is None else f"{v['acc']:.1f} [{v['lo']:.1f}, {v['hi']:.1f}]"
    print(f"\nSynthetic test ({a.scene}, accuracy % [95% CI])")
    print(f"  {'method':34}" + "".join(f"{c:>22}" for c in cols))
    for label, name, group in ROWS:
        print(f"  {label:34}" + "".join(f"{fmt(find(synth[c], name)):>22}" for c in cols) + f"   ({group})")
    print("\nVSTAT, direct answers, options shuffled (score %; random 26.1, most common answer 37.8)")
    for k, kn in (("", 16), ("_k32", 32), ("_k64", 64)):
        for i, who in enumerate(("untrained", "fine-tuned (naive)")):
            row = [vst[c][k][i] for c in cols]
            if any(v is not None for v in row):
                print(f"  {f'{who}, {kn} frames':34}" + "".join(f"{('--' if v is None else f'{v:.1f}'):>22}" for v in row))
    if a.latex:
        print("\n% LaTeX rows (accuracy only)")
        for label, name, _ in ROWS:
            vals = [find(synth[c], name) for c in cols]
            print(label.replace("->", "$\\to$") + " & " + " & ".join("--" if v is None else f"{v['acc']:.1f}" for v in vals) + r" \\")


if __name__ == "__main__":
    main()
