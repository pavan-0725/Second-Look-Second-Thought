"""Evaluate a checkpoint on generator val (steps 1.4 and 1.7 use the same code, so before/after are comparable).

Kinds (one JSONL per tag: $RESULTS_ROOT/val_<tag>.jsonl, appended and resumable):
  probe    Stage 0 probe prompt on event windows (box in/out, colored cups 3 colors). Events are sampled
           class-balanced: box 225 add / 225 remove, colored cups 150 per destination color.
  verify   verify prompt (options incl. 'none') on the same event windows + one no-event window per clip.
  log      transition log at u16 / o24 / r24 -> parse -> replay; F1@0.5/1/2 s, NED, coverage.
  oneshot  answer only at u16 / u24 / o24 / r24 (Stage 0 style, options randomized).
  textcot  gold transcript, step by step (first --textcot-clips clips per scene).
  repcount u16 one-shot on RepCount val (forgetting check; report only; skipped if its index is missing).
With --index (step 3.2: RepCount test) only that index is evaluated: kinds log (at --log-conds) and repcount.
With --suffix _dx (clips with distractor motion, same seeds and events) verify also asks about windows that
contain only a distractor burst (item dx<j>, gold 'none'). --log-conds adds budget conditions (step 2.2), incl.
c<K> = u16 + change-point frames (stc/core/sampling.py).

  python -m stc.experiments.eval_val --tag base --kinds probe verify log oneshot textcot repcount
  python -m stc.experiments.eval_val --tag sft_v1 --adapter checkpoints/sft_v1/adapter --kinds probe verify log repcount
"""
import argparse
import json
import os
import re
import sys
import zlib

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import paths as cfg  # noqa: E402
import pilot_run as s0  # noqa: E402

from stc.core import metrics as M  # noqa: E402
from stc.core import sampling  # noqa: E402
from stc.core.replay import gold_log, initial_state, replay, visible  # noqa: E402
from stc.model import prompts as P  # noqa: E402
from stc.model.parse import parse_log  # noqa: E402
from stc.model.runner import MODEL, Runner  # noqa: E402

LOG_CONDS = ["u16", "o24", "r24"]
ONESHOT_CONDS = ["u16", "u24", "o24", "r24"]
MAX_NEW = {"probe": 16, "verify": 16, "log": 384, "oneshot": 24, "textcot": 768, "repcount": 24}
# textcot: 384 (Stage 0) cut off colored-cups reasoning before its 'Answer:' line in step 1.2


def parse_answer(raw, meta):
    """Stage 0's parser, but only if the reply contains an answer line. Without one (e.g. a reply cut off by the
    token limit) the answer is unparsed (None) instead of the first option word found anywhere in the text."""
    return s0.parse(raw, meta) if re.search(r"answer\s*[:\-]", raw, re.I) else None


def rng_for(*parts):
    return np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))


def load_index(path):
    root = os.path.dirname(os.path.abspath(path))
    metas = [json.loads(l) for l in open(path)]
    for m in metas:
        m["frames_dir"] = os.path.join(root, m["frames_dir"])
    return metas


def action_of(meta):
    """RepCount: the exercise named in the question ('How many times is the <action> repetition performed ...')."""
    m = re.search(r"is the (.+?) repetition", meta.get("question", ""))
    return m.group(1).replace("_", " ") if m else None


def event_label(task, ev):
    return ("in" if ev["event"] == "add" else "out") if task == "box" else ev["after"]


def balanced_events(metas, task, per_class):
    """(meta, event_idx) items, an equal number per class (fewer if a class runs out)."""
    by = {}
    for m in metas:
        for ei, ev in enumerate(m["events"]):
            by.setdefault(event_label(task, ev), []).append((m, ei))
    rng = rng_for("balanced", task)
    out = []
    for lab in sorted(by):
        items = by[lab]
        for j in sorted(rng.choice(len(items), size=min(per_class, len(items)), replace=False)):
            out.append(items[j])
    return out


def distractor_windows(meta):
    """[(item, frames)]: 9 frames centred on each distractor burst at least 1 s away from every event."""
    fps, out = meta["fps"], []
    for j, b in enumerate(meta.get("distractors", [])):
        if all(b["t_end"] < e["t_start"] - 1.0 or b["t_start"] > e["t_end"] + 1.0 for e in meta["events"]):
            c = int(round((b["t_start"] + b["t_end"]) / 2 * fps))
            out.append((f"dx{j}", [f for f in range(c - 4, c + 5) if 0 <= f < meta["n_frames"]]))
    return out


def event_window(ev, meta):
    return s0.probe_window(ev, meta["n_frames"], meta["fps"])


def none_window(meta, rng):
    """Dense frames over [t-0.4, t+0.4] at a time with no event within 0.6 s (and after the colored-cups reveal)."""
    fps, ok = meta["fps"], []
    for f in range(int(2.0 * fps), meta["n_frames"] - 5):
        t = f / fps
        if all(t < e["t_start"] - 1.0 or t > e["t_end"] + 1.0 for e in meta["events"]):
            ok.append(f)
    if not ok:
        return None
    c = int(rng.choice(ok))
    return list(range(c - 4, c + 5))


class Eval:
    def __init__(self, args, runner, fout, done):
        self.a, self.run, self.fout, self.done = args, runner, fout, done

    def emit(self, key, meta, rec):
        rec = {"clip_id": meta["clip_id"], "task": meta["task"], "kind": key[1], "cond": key[2], "item": key[3],
               "ckpt": self.a.tag, "prompt_version": P.PROMPT_VERSION, "wording": self.a.box_wording, **rec}
        self.fout.write(json.dumps(rec) + "\n")
        self.fout.flush()
        self.n = getattr(self, "n", 0) + 1
        if self.n % 100 == 0:
            print(f"{self.n} new records (now: {meta['task']} {key[1]} {key[2]})", flush=True)

    def ask(self, content, paths, kind, fake):
        raw, n_in, n_out, lat = self.run(content, paths, MAX_NEW[kind], fake)
        return raw, {"raw": raw, "n_input_tokens": n_in, "gen_tokens": n_out, "latency_s": lat}

    # -- local questions ----------------------------------------------------------------------------------------
    def local(self, meta, kind, item, frames, gold):
        key = (meta["clip_id"], kind, "window", item)
        if key in self.done:
            return
        t, w = meta["task"], self.a.box_wording
        if kind == "probe":
            q, labels = P.box_probe("random", key, w) if t == "box" else P.colorcups_probe("random", key)
        else:
            q, labels = P.verify_prompt(t, "random", key, w)
        content, paths = P.frames_content(P.WINDOW_HEADER, frames, meta["fps"], meta["frames_dir"],
                                          q + P.ANSWER_SUFFIX)
        words = P.verify_spec(t, w)[1]
        raw, info = self.ask(content, paths, kind, "Answer: " + words[labels[rng_for(*key).integers(len(labels))]])
        pred = P.parse_label(raw, t, w, labels)
        self.emit(key, meta, {"frames": frames, "answer": gold, "pred": pred, "correct": pred == gold,
                              "options_shown": labels, **info})

    # -- whole-clip questions -----------------------------------------------------------------------------------
    def log(self, meta, cond):
        key = (meta["clip_id"], "log", cond, -1)
        if key in self.done:
            return
        t = meta["task"]
        frames = sampling.select(cond, meta, rng_for(self.a.seed, meta["clip_id"], cond))
        text, _ = P.log_prompt(t, "random", meta["clip_id"], action=action_of(meta),
                               question=meta.get("log_question"))      # step 3.5b: VSTAT counting questions
        content, paths = P.frames_content(P.OVERVIEW_HEADER, frames, meta["fps"], meta["frames_dir"], text)
        seen = gold_log(meta, frames)                                    # dry run: the observable gold log
        raw, info = self.ask(content, paths, "log", P.log_target(t, seen, meta.get("initial")))
        log, how = parse_log(raw)
        start = (log or {}).get("start") if t == "colorcups" else initial_state(meta)
        events = (log or {}).get("events", [])
        pred_states = replay(t, events, start) if log else []
        pred = pred_states[-1] if log else None
        gold_events = [dict(e, event="rep" if t == "repcount" else e["event"].replace(" ", ""))
                       for e in meta["events"]]
        gold_states = replay(t, gold_log(meta)["events"], initial_state(meta))
        stated = parse_answer(raw, meta)
        self.emit(key, meta, {
            "frames": frames, "answer": meta["answer"], "pred": None if pred is None else str(pred),
            "correct": pred is not None and str(pred) == meta["answer"], "stated": stated,
            "stated_correct": stated == meta["answer"], "parse_ok": log is not None, "parse_how": how,
            "log": log, "n_events": len(meta["events"]), "n_logged": len(events),
            "coverage": s0.coverage(frames, meta["events"], meta["fps"]),       # Stage 0 definition
            "vis_coverage": float(np.mean([any(visible(e, i / meta["fps"]) for i in frames) for e in meta["events"]])),
            **{f"f1_tau{tau}": M.prf(events, gold_events, tau)[2] for tau in (0.5, 1.0, 2.0)},
            "ned": M.ned(pred_states, gold_states) if log else 1.0,
            "abs_err": abs(int(pred) - int(meta["answer"])) if t in ("box", "repcount") and isinstance(pred, int) else None,
            **info})

    def oneshot(self, meta, cond, kind="oneshot"):
        key = (meta["clip_id"], kind, cond, -1)
        if key in self.done:
            return
        frames = s0.select(cond, meta, rng_for(self.a.seed, meta["clip_id"], cond))
        q, labels = (P.choice_question(meta, "random") if meta["answer_type"] == "choice"
                     else (meta["question"], None))
        content, paths = s0.build_messages(dict(meta, question=q), frames, cot=(cond == "textcot"))
        fake = "Answer: " + (str(rng_for(*key).choice(labels)) if labels else str(rng_for(*key).integers(0, 6)))
        raw, info = self.ask(content, paths, kind, fake)
        pred = parse_answer(raw, meta)
        correct, err = s0.score(pred, meta)
        self.emit(key, meta, {"frames": frames, "answer": meta["answer"], "pred": pred, "correct": bool(correct),
                              "abs_err": err, "options_shown": labels,
                              "coverage": s0.coverage(frames, meta["events"], meta["fps"]) if frames else None,
                              "n_events": len(meta["events"]), **info})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="names the results file: val_<tag>.jsonl")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit for the base model)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--kinds", nargs="+", default=["probe", "verify", "log", "oneshot", "textcot", "repcount"])
    ap.add_argument("--scenes", nargs="+", default=["box", "colorcups"])
    ap.add_argument("--box-wording", choices=["inout", "enterleave"], default="inout")
    ap.add_argument("--split", default="val")
    ap.add_argument("--suffix", default="", help="clip folder suffix: '_dx' = distractor version of the split")
    ap.add_argument("--index", default=None, help="evaluate this index instead of the generator scenes (step 3.2: "
                    "RepCount test; kinds log and repcount)")
    ap.add_argument("--log-conds", nargs="+", default=LOG_CONDS, help="frame conditions for kind 'log'")
    ap.add_argument("--limit", type=int, default=None, help="clips per scene (testing)")
    ap.add_argument("--per-class", type=int, default=None, help="probe events per class (default 450 / #classes)")
    ap.add_argument("--textcot-clips", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    out = a.out or os.path.join(os.environ.get("RESULTS_ROOT", os.path.join(REPO, "results")), f"val_{a.tag}.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    done = set()
    if os.path.exists(out):
        done = {(r["clip_id"], r["kind"], r["cond"], r["item"]) for r in map(json.loads, open(out))}
    runner = Runner(a.model, a.adapter, a.dry_run)
    with open(out, "a") as fout:
        E = Eval(a, runner, fout, done)
        for scene in ([] if a.index else a.scenes):
            metas = load_index(cfg.data(f"gen_{a.split}_{scene}{a.suffix}", "index.jsonl"))[: a.limit]
            n_cls = 2 if scene == "box" else 3
            per_class = a.per_class or 450 // n_cls
            if {"probe", "verify"} & set(a.kinds):
                for m, ei in balanced_events(metas, scene, per_class):
                    ev = m["events"][ei]
                    for kind in ("probe", "verify"):
                        if kind in a.kinds:
                            E.local(m, kind, ei, event_window(ev, m), event_label(scene, ev))
                if "verify" in a.kinds:
                    for m in metas:
                        w = none_window(m, rng_for("none", m["clip_id"]))
                        if w:
                            E.local(m, "verify", "none", w, "none")
                        for item, w in distractor_windows(m):
                            E.local(m, "verify", item, w, "none")
            for m in metas:
                if "log" in a.kinds:
                    for c in a.log_conds:
                        E.log(m, c)
                if "oneshot" in a.kinds:
                    for c in ONESHOT_CONDS:
                        E.oneshot(m, c)
            if "textcot" in a.kinds:
                for m in metas[: a.textcot_clips]:
                    E.oneshot(m, "textcot", kind="textcot")
            print(f"done {scene}")
        if a.index and "log" in a.kinds:
            for m in load_index(a.index)[: a.limit]:
                for c in a.log_conds:
                    E.log(m, c)
            print("done log")
        if "repcount" in a.kinds:
            idx = a.index or cfg.data("repcount_valid", "index.jsonl")
            if not os.path.exists(idx):
                print(f"SKIP repcount: {idx} not found")
            else:
                for m in load_index(idx)[: a.limit]:
                    E.oneshot(m, "u16", kind="repcount")
                print("done repcount")
    print(f"results: {out}")


if __name__ == "__main__":
    main()
