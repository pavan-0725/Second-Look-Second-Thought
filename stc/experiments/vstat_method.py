"""Step 3.5b (minimal, decided 2026-12-17): the method on VSTAT's event-counting questions.

Decisions (fixed before any run): routing = the text rule below (D18: questions that count occurrences of an event;
order_packing and block_counting excluded); corrections = change-point search only, no verify (the model was trained
to verify add / remove / cup moves, not generic events) and no controller (D20); questions outside the routed set keep
the untrained model's direct answer (D19) when a full-benchmark score is computed. Prompt: prompts.log_prompt with
`question` (the benchmark question; each occurrence logged as a 'rep' event, replay counts them).

  route    CPU: routed questions -> $DATA_ROOT/vstat_clips/routed.json
  prep     CPU: routed videos at FPS frames/s (long side <= 448) + change.npy -> $DATA_ROOT/vstat_clips/<video>/;
                index.jsonl with one clip per routed question (task 'repcount', so replay = count of logged events)
  analyze  CPU: on the routed questions, score (MRA, official numeric metric) of the fine-tuned model's log + replay at
                u16 / u24 / c24 (eval_val --index records) next to the direct answers of both models at 16 / 32 / 64
                frames; paired CIs; parse rate; logged / gold ratio; full-benchmark score with the routed answers swapped in.
  Unparsed logs: scored 0 ('no fallback') and, pre-registered, with the fine-tuned model's 16-frame direct answer
  ('fallback'); both are reported.

  python -m stc.experiments.vstat_method route
  python -m stc.experiments.vstat_method prep
  python -m stc.experiments.eval_val --index $DATA_ROOT/vstat_clips/index.jsonl --kinds log --log-conds u16 u24 c24 \
      --adapter <ckpt>/adapter --out $RESULTS_ROOT/vstat_method_sft_v1.jsonl
  python -m stc.experiments.vstat_method analyze --results $RESULTS_ROOT
"""
import argparse
import json
import os
import re
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import paths as cfg  # noqa: E402

from stc.core.metrics import paired_bootstrap  # noqa: E402
from stc.experiments.vstat_eval import QA, mra, questions  # noqa: E402

CLIPS = cfg.data("vstat_clips")
FPS, MAX_SIDE = 5.0, 448
INCLUDE = re.compile(r"how many (times|goals|serves|punches|pushes|steps|shots|points|jumps|passes|hits|rounds|laps|"
                     r"reps|repetitions)|in total|number of times", re.I)
EXCLUDE = re.compile(r"different|remain|required|rank|which|left|still", re.I)
EXCLUDE_TASKS = {"order_packing", "block_counting"}


def routed(q):
    return (q["answer_type"] == "numeric" and q["source_task"] not in EXCLUDE_TASKS
            and bool(INCLUDE.search(q["question"])) and not EXCLUDE.search(q["question"]))


def clip_id(qid):
    return "vstat_" + qid.replace("/", "__")


def route(a):
    qs = [q for q in questions(a.qa) if routed(q)]
    os.makedirs(CLIPS, exist_ok=True)
    json.dump([{"qid": q["qid"], "video_path": q["video_path"], "question": q["question"], "answer": q["answer"]}
               for q in qs], open(os.path.join(CLIPS, "routed.json"), "w"), indent=1)
    print(f"routed {len(qs)} questions ({len({q['video_path'] for q in qs})} videos) -> {CLIPS}/routed.json")


def prep(a):
    import cv2
    from repcount_prep import fit32
    from stc.experiments.repcount_change import change_of
    qs = json.load(open(os.path.join(CLIPS, "routed.json")))
    root = os.path.dirname(os.path.abspath(a.qa))
    vids = {}
    for v in sorted({q["video_path"] for q in qs}):
        key = os.path.splitext(v)[0].replace("/", "__")
        clip = os.path.join(CLIPS, key)
        meta_p = os.path.join(clip, "video.json")
        if not os.path.exists(meta_p):
            cap = cv2.VideoCapture(os.path.join(root, v))
            vfps, nsrc = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            n = int(nsrc / vfps * FPS)
            want = [min(nsrc - 1, int(round(k / FPS * vfps))) for k in range(n)]
            os.makedirs(os.path.join(clip, "frames"), exist_ok=True)
            got, pos, last = 0, 0, None
            for k, f in enumerate(want):                    # sequential reads: seeking is unreliable in some mp4s
                while pos < f:
                    if not cap.grab():
                        break
                    pos += 1
                if pos == f:
                    ok, img = cap.read()
                    pos += 1
                    if ok:
                        last = cv2.resize(img, fit32(img.shape[1], img.shape[0], MAX_SIDE))
                if last is None:
                    break
                cv2.imwrite(os.path.join(clip, "frames", f"{k:06d}.jpg"), last, [cv2.IMWRITE_JPEG_QUALITY, 85])
                got += 1                                    # a missing frame repeats the previous one (as repcount_fill_gaps)
            cap.release()
            if got < 16:
                print(f"SKIP {v}: only {got} frames")
                continue
            np.save(os.path.join(clip, "change.npy"), change_of(os.path.join(clip, "frames"), got))
            json.dump({"video_path": v, "n_frames": got, "src_fps": vfps}, open(meta_p, "w"))
        vids[v] = (key, json.load(open(meta_p))["n_frames"])
    with open(os.path.join(CLIPS, "index.jsonl"), "w") as idx:
        for q in qs:
            if q["video_path"] not in vids:
                continue
            key, n = vids[q["video_path"]]
            idx.write(json.dumps({
                "clip_id": clip_id(q["qid"]), "qid": q["qid"], "source": "vstat", "task": "repcount", "fps": FPS,
                "n_frames": n, "duration": round(n / FPS, 2), "frames_dir": f"{key}/frames",
                "question": q["question"], "log_question": q["question"], "answer": str(q["answer"]),
                "answer_type": "number", "choices": None, "events": []}) + "\n")
    print(f"{len(vids)} videos, index with {sum(1 for _ in open(os.path.join(CLIPS, 'index.jsonl')))} questions")


def analyze(a):
    R = a.results
    qs = {q["qid"]: q for q in questions(a.qa)}
    idx = [json.loads(l) for l in open(os.path.join(CLIPS, "index.jsonl"))]
    ids = [m["qid"] for m in idx]
    gold = {m["qid"]: int(m["answer"]) for m in idx}
    rows = {}
    direct = {}
    for k in ("", "_k32", "_k64"):
        for who, f in (("untrained", "vstat_base"), ("fine-tuned", "vstat_sft_v1")):
            path = os.path.join(R, f"{f}{k}.jsonl")          # a file may hold both option orders: keep shuffled
            d = {r["qid"]: r for r in map(json.loads, open(path)) if r.get("order", "random") == "random"} \
                if os.path.exists(path) else {}
            if d:
                direct[(who, k)] = d
                if all(i in d for i in ids):
                    rows[f"{who}, direct answer, {k[2:] or '16'} frames"] = {i: d[i]["score"] for i in ids}
    ft16 = direct.get(("fine-tuned", ""), {})
    M = {}
    for r in map(json.loads, open(os.path.join(R, a.method_file))):
        if r.get("kind") == "log":
            M.setdefault(r["cond"], {})[r["clip_id"]] = r
    by_clip = {clip_id(i): i for i in ids}
    stats = {}
    for cond, recs in sorted(M.items()):
        rr = {by_clip[c]: r for c, r in recs.items() if c in by_clip}
        if len(rr) < len(ids):
            print(f"{cond}: {len(rr)} of {len(ids)} questions done; skipped")
            continue
        pred = {i: (int(rr[i]["pred"]) if rr[i]["pred"] is not None else None) for i in ids}
        rows[f"fine-tuned, log + replay, {cond}"] = {i: mra(pred[i], gold[i]) for i in ids}
        if ft16:
            rows[f"fine-tuned, log + replay, {cond}, fallback"] = {
                i: mra(pred[i], gold[i]) if pred[i] is not None else ft16[i]["score"] for i in ids}
        ratio = [len((rr[i]["log"] or {}).get("events", [])) / gold[i] for i in ids if rr[i]["parse_ok"] and gold[i] > 0]
        stats[cond] = {"parse": 100 * np.mean([rr[i]["parse_ok"] for i in ids]),
                       "logged_over_gold_median": float(np.median(ratio)) if ratio else float("nan")}
    print(f"VSTAT event-counting questions routed to the method: {len(ids)} (official numeric score, MRA %; 95% CI)")
    for k, v in rows.items():
        m, lo, hi = paired_bootstrap([v[i] for i in ids], np.zeros(len(ids)))
        print(f"  {k:46} {m:5.1f} [{lo:5.1f}, {hi:5.1f}]")
    for cond, s in stats.items():
        print(f"  {cond}: logs parsed {s['parse']:.1f}%, median logged / gold count {s['logged_over_gold_median']:.2f}")
    print("paired differences (points, 95% CI):")
    ref = [r for r in ("fine-tuned, direct answer, 16 frames", "untrained, direct answer, 16 frames") if r in rows]
    for x in [k for k in rows if "log + replay" in k]:
        for y in ref + [k for k in ("fine-tuned, log + replay, u16",) if k in rows and k != x and "fallback" not in x]:
            m, lo, hi = paired_bootstrap([rows[x][i] for i in ids], [rows[y][i] for i in ids])
            print(f"  {x}  -  {y}: {m:+.1f} [{lo:+.1f}, {hi:+.1f}]{'  *' if lo > 0 or hi < 0 else ''}")
    base16 = direct.get(("untrained", ""), {})
    if base16:
        allq = sorted(q for q in base16 if q in qs)
        print(f"full benchmark ({len(allq)} questions, options shuffled; routed questions swapped in, others = untrained "
              "direct answer at 16 frames):")
        ref_all = [base16[q]["score"] for q in allq]
        cands = {"untrained, direct answer, 16 frames": ref_all}
        if ft16 and all(q in ft16 for q in allq):
            cands["fine-tuned, direct answer, 16 frames (all questions)"] = [ft16[q]["score"] for q in allq]
        for k, v in rows.items():
            if "log + replay" in k:
                cands[f"{k} (routed) + untrained direct (rest)"] = [v[q] if q in v else base16[q]["score"] for q in allq]
        for k, v in cands.items():
            m, lo, hi = paired_bootstrap(v, np.zeros(len(v)))
            d, dlo, dhi = paired_bootstrap(v, ref_all)
            print(f"  {k:72} {m:5.1f} [{lo:5.1f}, {hi:5.1f}]   vs untrained {d:+.1f} [{dlo:+.1f}, {dhi:+.1f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["route", "prep", "analyze"])
    ap.add_argument("--qa", default=QA)
    ap.add_argument("--results", default=os.environ.get("RESULTS_ROOT", os.path.join(REPO, "results")))
    ap.add_argument("--method-file", default="vstat_method_sft_v1.jsonl")
    a = ap.parse_args()
    {"route": route, "prep": prep, "analyze": analyze}[a.mode](a)


if __name__ == "__main__":
    main()
