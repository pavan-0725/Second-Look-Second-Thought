"""Corrective actions on a History (proposal §5.4, D5-A): search(window) / verify(t) / replay / stop.

A History is one clip's current evidence: frames seen, the latest transition log, the current answer, the actions
taken and their cost. Actions return a NEW History (the input is untouched), so rollouts can execute every
candidate from the same history.

  h0 = overview(runner, meta, s0.uniform(n, 16))
  h1 = search(runner, h0, window)      # +8 frames inside the window, log re-generated on all frames (model call)
  h1 = verify(runner, h0, t)           # dense frames around t, local question, log edited, answer = replay
  h1 = replay(h0)                      # answer = replay of the current log (no model call)
  outcome(h1)                          # A (answer correct), E (log quality), F1, coverage, cost

Prompts, decoding limits and parsers are the frozen step 1.7 ones (eval_val / prompts / parse).
"""
import copy
import dataclasses

import numpy as np

from stc.core import change_score as CS
from stc.core import metrics as M
from stc.core.replay import MOVE, gold_log, initial_state, replay as replay_states, visible
from stc.experiments.eval_val import MAX_NEW, parse_answer
from stc.model import prompts as P
from stc.model.parse import parse_log

K_SEARCH = 8           # frames added by one search (proposal §5.4)
VERIFY_HALF = 0.6      # verify looks at [t - 0.6 s, t + 0.6 s] ...
VERIFY_CAP = 12        # ... with at most 12 frames
MERGE_TAU = 0.6        # verify replaces logged events within this many seconds of t
N_SEARCH_CANDIDATES = 3


@dataclasses.dataclass
class History:
    meta: dict
    frames: list                      # sorted frame indices seen so far (overview + searches)
    log: dict = None                  # latest parsed log ({"start"?, "events", "state"}) or None
    answer: str = None                # current answer (model's stated answer, or a replay)
    steps: list = dataclasses.field(default_factory=list)    # one dict per call/action, incl. the overview
    wording: str = "inout"

    @property
    def task(self):
        return self.meta["task"]

    @property
    def events(self):
        return list((self.log or {}).get("events", []))

    @property
    def start(self):
        return (self.log or {}).get("start") if self.task == "colorcups" else initial_state(self.meta)

    def cost(self):
        """Summed cost of every model call so far (the overview included)."""
        keys = ("latency_s", "n_input_tokens", "gen_tokens")
        return {k: float(sum(s.get(k, 0) for s in self.steps)) for k in keys} | {
            "calls": sum(1 for s in self.steps if "latency_s" in s)}

    def branch(self):
        return copy.deepcopy(self)


def replayed_answer(task, events, start):
    return None if start is None and task == "colorcups" else str(replay_states(task, events, start)[-1])


# ----------------------------------------------------------------------------- the log call
def log_call(runner, meta, frames, wording="inout"):
    """One transition-log call on `frames` (exactly the eval_val log prompt). Returns (log, stated, step)."""
    t = meta["task"]
    text, _ = P.log_prompt(t, "random", meta["clip_id"])
    content, paths = P.frames_content(P.OVERVIEW_HEADER, frames, meta["fps"], meta["frames_dir"], text)
    fake = P.log_target(t, gold_log(meta, frames), meta.get("initial"))       # dry run: observable gold log
    raw, n_in, n_out, lat = runner(content, paths, MAX_NEW["log"], fake)
    log, how = parse_log(raw)
    stated = parse_answer(raw, meta)
    step = {"type": "log", "n_frames": len(frames), "raw": raw, "parse_how": how,
            "latency_s": lat, "n_input_tokens": n_in, "gen_tokens": n_out}
    return log, stated, step


def overview(runner, meta, frames, wording="inout"):
    """h0: the log on the overview frames; the answer is the model's stated answer."""
    frames = sorted(set(int(f) for f in frames))
    log, stated, step = log_call(runner, meta, frames, wording)
    step["type"] = "overview"
    return History(meta, frames, log, stated, [step], wording)


# ----------------------------------------------------------------------------- search(w)
def search_frames(h, w, k=K_SEARCH):
    """w = "cp": k frames at the strongest change the log does not explain yet, anywhere in the clip (D13 decision
    2026-12-03: on clean clips change-point frames are near-oracle, so search must be able to use them).
    w = (start_s, end_s): k frames spread evenly over the window's frames that have not been seen yet."""
    if w == "cp":
        return sorted(CS.segment_frames(CS.unexplained(h.meta, h.events), h.frames, k))
    pool = [f for f in CS.window_frames(h.meta, w) if f not in set(h.frames)]
    if len(pool) <= k:
        return pool
    return [pool[int(round(j))] for j in np.linspace(0, len(pool) - 1, k)]


def search(runner, h, w):
    added = search_frames(h, w)
    out = h.branch()
    out.frames = sorted(set(h.frames) | set(added))
    log, stated, step = log_call(runner, h.meta, out.frames, h.wording)
    out.log, out.answer = log, stated
    out.steps.append({**step, "type": "search", "arg": w if w == "cp" else list(w), "added_frames": added})
    return out


# ----------------------------------------------------------------------------- verify(t)
def verify_frames(meta, t):
    fps, n = meta["fps"], meta["n_frames"]
    idx = list(range(max(0, int(round((t - VERIFY_HALF) * fps))), min(n - 1, int(round((t + VERIFY_HALF) * fps))) + 1))
    if len(idx) > VERIFY_CAP:
        idx = [idx[int(round(j))] for j in np.linspace(0, len(idx) - 1, VERIFY_CAP)]
    return idx


def gold_window_label(meta, frames):
    """Dry-run answer for a verify window: the event visible in it (largest overlap), else 'none'."""
    fps, best = meta["fps"], (0, "none")
    for e in meta["events"]:
        k = sum(visible(e, f / fps) for f in frames)
        if k > best[0]:
            lab = ("in" if e["event"] == "add" else "out") if meta["task"] == "box" else e["after"]
            best = (k, lab)
    return best[1]


def merge_verify(task, events, start, t, label):
    """Edit a log with a verify answer at time t: logged events within MERGE_TAU of t are replaced by the verified
    event (kept at the nearest replaced event's time, else at t); 'none' deletes them. Colored cups: the source cup
    is the replaced move's source if there is one, else the ball's cup just before t according to the remaining
    log (no event if unknown or the same cup)."""
    near = [e for e in events if abs(float(e["t"]) - t) <= MERGE_TAU]
    keep = [e for e in events if e not in near]
    if label in (None, "none"):
        return keep if label == "none" else list(events)
    te = round(float(min(near, key=lambda e: abs(float(e["t"]) - t))["t"]) if near else t, 1)
    if task == "box":
        new = {"t": te, "event": "add" if label == "in" else "remove"}
    else:
        nearest = min(near, key=lambda e: abs(float(e["t"]) - t)) if near else None
        m = MOVE.fullmatch(str(nearest["event"]).replace(" ", "")) if nearest else None
        if m:                         # verify asks only for the destination: keep the logged move's source cup
            src = m.group(1)          # (a replayed source is wrong whenever an earlier move was missed)
        elif start is None:
            return keep
        else:
            src = replay_states(task, [e for e in keep if float(e["t"]) < te], start)[-1]
        if src == label:
            return keep
        new = {"t": te, "event": f"move({src}->{label})"}
    return sorted(keep + [new], key=lambda e: float(e["t"]))


def verify(runner, h, t):
    meta, task = h.meta, h.task
    frames = verify_frames(meta, t)
    item = f"{meta['clip_id']}|verify|{t:.1f}"
    q, labels = P.verify_prompt(task, "random", item, h.wording)
    content, paths = P.frames_content(P.WINDOW_HEADER, frames, meta["fps"], meta["frames_dir"], q + P.ANSWER_SUFFIX)
    words = P.verify_spec(task, h.wording)[1]
    raw, n_in, n_out, lat = runner(content, paths, MAX_NEW["verify"], "Answer: " + words[gold_window_label(meta, frames)])
    label = P.parse_label(raw, task, h.wording, labels)
    out = h.branch()
    events = merge_verify(task, h.events, h.start, t, label)
    out.log = {**(h.log or {}), "events": events}
    out.log["state"] = replayed_answer(task, events, h.start)
    out.answer = out.log["state"]
    out.steps.append({"type": "verify", "arg": t, "window": frames, "label": label, "raw": raw,
                      "latency_s": lat, "n_input_tokens": n_in, "gen_tokens": n_out})
    return out


# ----------------------------------------------------------------------------- replay / stop
def replay(h):
    out = h.branch()
    if h.log is not None:
        out.answer = replayed_answer(h.task, h.events, h.start)
    out.steps.append({"type": "replay"})
    return out


def stop(h):
    return h


# ----------------------------------------------------------------------------- candidates and scoring
def candidates(h, n_search=N_SEARCH_CANDIDATES):
    """Candidate actions from h (proposal §11 step 2.3): search at the unexplained change points ("cp") and in the
    top windows by unexplained change (n_search in all; none if no change is unexplained), verify at every logged
    event and at the strongest unexplained change, replay, stop."""
    out = []
    s = CS.unexplained(h.meta, h.events)
    if s.max() > 0:
        out.append(("search", "cp"))
        scores = CS.window_scores(h.meta, h.frames, h.events)
        for i in sorted(range(len(scores)), key=lambda i: -scores[i])[: n_search - 1]:
            if scores[i] > 0:
                out.append(("search", CS.windows(h.meta)[i]))
    for e in h.events:
        try:
            out.append(("verify", round(float(e["t"]), 1)))
        except (KeyError, TypeError, ValueError):
            continue
    if s.max() > 0:
        out.append(("verify", round(int(s.argmax()) / h.meta["fps"], 1)))
    return out + [("replay", None), ("stop", None)]


def execute(runner, h, action):
    kind, arg = action
    if kind == "search":
        return search(runner, h, arg)
    if kind == "verify":
        return verify(runner, h, arg)
    return replay(h) if kind == "replay" else stop(h)


def outcome(h, tau=1.0, beta=0.5):
    """Scores of a history against the gold events: A (answer correct), E (log quality, proposal §5.6), etc."""
    meta, task = h.meta, h.task
    gold_events = [dict(e, event=e["event"].replace(" ", "")) for e in meta["events"]]
    gold_states = replay_states(task, gold_log(meta)["events"], initial_state(meta))
    ok = h.log is not None and (task != "colorcups" or h.start is not None)
    pred_states = replay_states(task, h.events, h.start) if ok else []
    fps = meta["fps"]
    return {
        "A": int(h.answer is not None and str(h.answer) == str(meta["answer"])),
        "E": M.log_quality(h.events, pred_states, gold_events, gold_states, tau, beta) if ok else 0.0,
        **{f"f1_tau{t}": M.prf(h.events, gold_events, t)[2] for t in (0.5, 1.0, 2.0)},
        "ned": M.ned(pred_states, gold_states) if ok else 1.0,
        "vis_coverage": float(np.mean([any(visible(e, f / fps) for f in h.frames) for e in meta["events"]])),
        "abs_err": (abs(int(h.answer) - int(meta["answer"])) if task == "box" and h.answer is not None
                    and str(h.answer).lstrip("-").isdigit() else None),
        "n_frames": len(h.frames), "n_logged": len(h.events), "parse_ok": h.log is not None, **h.cost(),
    }
