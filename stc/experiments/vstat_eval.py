"""VSTAT transfer test (step 3.3; proposal §6.1, §11): base vs SFT, one-shot, 16 uniform timestamped frames. Run once;
tune nothing. The controller cannot run here (VSTAT has final answers only: no event times or types).

  prep     CPU: 16 uniform frames per available video -> $DATA_ROOT/vstat_frames/ (JPEG, long side <= 448, + index);
           --k 32 / 64 (step 3.5c) -> $DATA_ROOT/vstat_frames_k<k>/
  run      GPU: every question in the filtered QA file (vstat_filter.py), options in a seeded random order; with
           --order fixed only the multiple-choice questions, in the official order (the step 1.1 position-bias test)
  analyze  CPU: official scoring per source (synthetic / youtube / self_recorded): multiple choice = last standalone
           A-D letter, accuracy; numeric = last integer, MRA over thresholds .50:.95:.05; score = mean over questions.
           Paired bootstrap SFT - base and random - fixed order, plus the letters picked vs the gold letters.

Prompt = the official lmms-eval text (data/vstat/lmms_eval/tasks/vstat/utils.py: doc_to_text, default kwargs) after
our frame format (proposal §5.1: "t=3.2s" + image, in time order) instead of a video input; with randomized order the
options in the question are rebuilt in the same layout. Scores are therefore close to, not identical with, the
official harness (which also uses more frames: Qwen3-VL-2B 29.4 is its best of 16-128).

  python -m stc.experiments.vstat_eval prep
  python -m stc.experiments.vstat_eval run --tag base --out results/vstat_base.jsonl
  python -m stc.experiments.vstat_eval run --tag sft_v1 --adapter checkpoints/sft_v1/adapter --out results/vstat_sft_v1.jsonl
  python -m stc.experiments.vstat_eval analyze results/vstat_base.jsonl results/vstat_sft_v1.jsonl
"""
import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import paths as cfg  # noqa: E402

from stc.core.metrics import paired_bootstrap  # noqa: E402
from stc.model import prompts as P  # noqa: E402

QA = cfg.data("vstat", "data", "vstat", "vstat_qa_available.json")
FRAMES = cfg.data("vstat_frames")
K, MAX_SIDE, MAX_NEW = 16, 448, 128
LETTERS = "ABCD"
# official lmms-eval text (vstat.yaml default kwargs, utils.py NUMERICAL_INSTRUCTIONS)
MCQ_POST = "Do not response anything other than a single letter from the given choices!"
NUM_POST = "Do not response anything other than a single number!"
COUNT_INSTR = "Return only the final count as a single integer.\nAnswer:"
NUM_INSTR = {"book": "Return only a single integer (positive, negative, or 0).\nAnswer:",
             **{t: COUNT_INSTR for t in ("packing_order_green", "packing_order_blue", "packing_order_yellow",
                                         "packing_order_chopsticks", "showing_card_count_diamond",
                                         "showing_card_count_heart", "showing_card_count_club",
                                         "showing_card_count_spade")}}


def questions(qa_path):
    payload = json.load(open(qa_path))
    return [dict(q, qid=f"{q['source_task']}/{q['video_id']}") for qs in payload["data"].values() for q in qs]


# ----------------------------------------------------------------------------- prompt
def options_text(q, order):
    """(question text, choices in display order). fixed = the official text verbatim; random = the options shuffled
    (seeded per question) and rebuilt in the question's own layout: '\\n\\n(A) x\\n(B) y' or ' Options: A = x; B = y.'"""
    choices = list(q["choices"])
    if order == "fixed":
        return q["question"].strip(), choices
    shown = P.order_options(choices, "random", q["qid"])
    m = re.search(r"\n\s*\(A\)", q["question"])
    if m:
        return (q["question"][: m.start()].rstrip() + "\n\n"
                + "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(shown))), shown
    if " Options: " in q["question"]:
        return (q["question"].split(" Options: ")[0] + " Options: "
                + "; ".join(f"{LETTERS[i]} = {c}" for i, c in enumerate(shown)) + "."), shown
    raise ValueError(f"{q['qid']}: no option layout found")


def doc_text(q, order):
    """Official doc_to_text (pre_prompt empty). Returns (text, gold: letter for multiple choice, int for numeric)."""
    if q["choices"]:
        text, shown = options_text(q, order)
        n = len(shown)
        body = f"Watch the full video carefully before answering.\n\nQuestion: {text}"
        if n >= 2:
            body += f"\n\nPlease answer with the letter ({', '.join(LETTERS[:n - 1])}, or {LETTERS[n - 1]})."
        return f"{body}\n\n{MCQ_POST}", LETTERS[shown.index(q["choices"][q["answer_index"]])]
    body = f"Watch the full video carefully before answering.\n\nQuestion: {q['question'].strip()}"
    if q["source_task"] in NUM_INSTR:
        body += f"\n\n{NUM_INSTR[q['source_task']]}"
    return f"{body}\n\n{NUM_POST}", int(q["answer"])


# ----------------------------------------------------------------------------- official scoring
def parse_pred(raw, is_mcq):
    if is_mcq:
        m = re.findall(r"\b([A-D])\b", str(raw).upper())
        return m[-1] if m else None
    m = [int(x) for x in re.findall(r"-?\d+", str(raw))]
    return m[-1] if m else None


def mra(pred, target, start=0.5, end=0.95, interval=0.05):
    if pred is None:
        return 0.0
    if target == 0:
        rel = 0.0 if pred == 0 else float("inf")
    else:
        rel = abs(pred - target) / abs(target)
    th = np.linspace(start, end, int((end - start) / interval + 2))
    return float((rel <= 1 - th).mean())


def score(pred, gold, is_mcq):
    return float(pred == gold) if is_mcq else mra(pred, gold)


# ----------------------------------------------------------------------------- prep (CPU)
def prep(a):
    import cv2
    sys.path.insert(0, os.path.join(REPO, "stage0"))
    from pilot_run import uniform
    from repcount_prep import fit32
    root = os.path.dirname(os.path.abspath(a.qa))
    videos = sorted({q["video_path"] for q in questions(a.qa)})[: a.limit]
    os.makedirs(FRAMES, exist_ok=True)
    idx_path = os.path.join(FRAMES, "index.jsonl")
    done = {json.loads(l)["video_path"] for l in open(idx_path)} if os.path.exists(idx_path) else set()
    with open(idx_path, "a") as idx:
        for v in videos:
            if v in done:
                continue
            cap = cv2.VideoCapture(os.path.join(root, v))
            fps, n = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            want = uniform(n, K)
            out_dir = os.path.join(FRAMES, os.path.splitext(v)[0])
            os.makedirs(out_dir, exist_ok=True)
            files, times = [], []
            for f in want:                                   # read sequentially: seeking is unreliable in some mp4s
                while cap.get(cv2.CAP_PROP_POS_FRAMES) < f:
                    if not cap.grab():
                        break
                ok, img = cap.read()
                if not ok:
                    break
                name = f"{len(files):06d}.jpg"
                cv2.imwrite(os.path.join(out_dir, name), cv2.resize(img, fit32(img.shape[1], img.shape[0], MAX_SIDE)),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                files.append(os.path.join(os.path.splitext(v)[0], name))
                times.append(round(f / fps, 2))
            cap.release()
            if len(files) < K:
                print(f"WARN {v}: {len(files)} of {K} frames (n={n})")
            idx.write(json.dumps({"video_path": v, "fps": fps, "n_src": n, "frames": files, "times": times}) + "\n")
            idx.flush()
    print(f"frames for {len(videos)} videos in {FRAMES}")


# ----------------------------------------------------------------------------- run (GPU)
def run(a):
    from stc.model.runner import MODEL, Runner
    frames = {r["video_path"]: r for r in map(json.loads, open(os.path.join(FRAMES, "index.jsonl")))}
    qs = [q for q in questions(a.qa) if a.order == "random" or q["choices"]][: a.limit]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = {(r["qid"], r["order"]) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()
    runner = Runner(a.model or MODEL, a.adapter, a.dry_run)
    n = 0
    with open(a.out, "a") as fout:
        for q in qs:
            if (q["qid"], a.order) in done:
                continue
            fr = frames[q["video_path"]]
            text, gold = doc_text(q, a.order)
            content = [{"type": "text", "text": P.OVERVIEW_HEADER}]
            for t in fr["times"]:
                content += [{"type": "text", "text": f"t={t:.1f}s"}, {"type": "image"}]
            content.append({"type": "text", "text": "\n" + text})
            paths = [os.path.join(FRAMES, f) for f in fr["frames"]]
            raw, n_in, n_out, lat = runner(content, paths, MAX_NEW, fake=str(gold))
            pred = parse_pred(raw, bool(q["choices"]))
            fout.write(json.dumps({
                "qid": q["qid"], "source": q["video_source"], "task": q["source_task"], "is_mcq": bool(q["choices"]),
                "order": a.order, "ckpt": a.tag, "n_choices": len(q["choices"]), "gold": gold, "raw": raw,
                "pred": pred, "score": score(pred, gold, bool(q["choices"])), "n_input_tokens": n_in,
                "gen_tokens": n_out, "latency_s": lat}) + "\n")
            fout.flush()
            n += 1
            if n % 100 == 0:
                print(f"{n} new records", flush=True)
    print(f"results: {a.out}")


# ----------------------------------------------------------------------------- analyze (CPU)
def analyze(a):
    R = [json.loads(l) for p in a.files for l in open(p)]
    by = defaultdict(dict)                                   # (ckpt, order) -> qid -> record
    for r in R:
        by[(r["ckpt"], r["order"])][r["qid"]] = r
    sources = ("synthetic", "youtube", "self_recorded")
    print("VSTAT (available questions; reference: random 26.1, frequency prior 37.8, Qwen3-VL-2B published 29.4)")
    print(f"  {'model / order':22} {'all':>14} " + " ".join(f"{s:>14}" for s in sources) + f" {'MC acc':>8} {'num MRA':>8}")
    for (ck, order), d in sorted(by.items()):
        rs = list(d.values())

        def cell(xs):
            if not xs:
                return f"{'-':>14}"
            m, lo, hi = paired_bootstrap([x["score"] for x in xs], np.zeros(len(xs)))
            return f"{m:5.1f} [{lo:4.1f},{hi:4.1f}]"
        mc = [x["score"] for x in rs if x["is_mcq"]]
        nu = [x["score"] for x in rs if not x["is_mcq"]]
        print(f"  {ck + ' / ' + order:22} {cell(rs)} " + " ".join(cell([x for x in rs if x['source'] == s])
                                                               for s in sources)
              + f" {100 * np.mean(mc) if mc else float('nan'):8.1f} {100 * np.mean(nu) if nu else float('nan'):8.1f}"
              + f"   (n={len(rs)})")
    print("paired differences (points, 95% CI, same questions):")
    keys = sorted(by)
    for x in keys:
        for y in keys:
            same_order = x[1] == y[1] and x[0] != y[0] and x[0] != "base" and y[0] == "base"
            same_ckpt = x[0] == y[0] and x[1] == "random" and y[1] == "fixed"
            if not (same_order or same_ckpt):
                continue
            ids = sorted(set(by[x]) & set(by[y]))
            m, lo, hi = paired_bootstrap([by[x][i]["score"] for i in ids], [by[y][i]["score"] for i in ids])
            print(f"  {x[0]}/{x[1]} - {y[0]}/{y[1]} (n={len(ids)}): {m:+.1f} [{lo:+.1f}, {hi:+.1f}]"
                  f"{'  *' if lo > 0 or hi < 0 else ''}")
    print("multiple choice, letters picked vs gold (position bias; 4-option questions):")
    for (ck, order), d in sorted(by.items()):
        rs = [x for x in d.values() if x["is_mcq"] and x["n_choices"] == 4]
        if rs:
            pk, gd = Counter(x["pred"] for x in rs), Counter(x["gold"] for x in rs)
            print(f"  {ck + ' / ' + order:22} picked " + " ".join(f"{l} {100 * pk[l] / len(rs):4.1f}%" for l in LETTERS)
                  + f"  none {100 * pk[None] / len(rs):4.1f}%   gold " + " ".join(f"{l} {100 * gd[l] / len(rs):4.1f}%"
                                                                            for l in LETTERS))
    excl = os.path.splitext(a.qa)[0] + "_missing.json"
    if os.path.exists(excl):
        print(f"excluded (video unavailable): {dict(Counter(q['video_source'] for q in json.load(open(excl))))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "run", "analyze"])
    ap.add_argument("files", nargs="*", help="analyze: result files")
    ap.add_argument("--qa", default=QA, help="filtered QA file from vstat_filter.py (default: %(default)s)")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--order", choices=["random", "fixed"], default="random")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--k", type=int, default=16, help="frames per video (step 3.5c: 32, 64; own frame folder)")
    a = ap.parse_intermixed_args()                   # files may come after the options
    global K, FRAMES
    if a.k != K:                                     # 16 keeps the step 3.3 folder and results unchanged
        K, FRAMES = a.k, cfg.data(f"vstat_frames_k{a.k}")
    {"prep": prep, "run": run, "analyze": analyze}[a.mode](a)


if __name__ == "__main__":
    main()
