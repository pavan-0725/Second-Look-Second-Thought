"""Transition logs and deterministic replay (proposal §5.2–5.3).

A log is {"events": [{"t": 3.2, "event": "add"}, ...], "state": ...}. Event vocabularies:
  box        add | remove                     state = count, starts at 0
  colorcups  move(<from>-><to>)               state = color of the cup holding the ball
  repcount   rep                              state = count, starts at 0
"""
import re

MOVE = re.compile(r"move\((\w+)\s*->\s*(\w+)\)")


def initial_state(meta):
    return meta.get("initial") if meta["task"] == "colorcups" else 0


def apply(task, state, event):
    """State after one logged event. Unknown events leave the state unchanged."""
    if task in ("box", "repcount"):
        return state + {"add": 1, "remove": -1, "rep": 1}.get(event, 0)
    if task == "colorcups":
        m = MOVE.fullmatch(event.replace(" ", ""))
        return m.group(2) if m else state          # the ball visibly ends in the destination cup
    raise ValueError(task)


def replay(task, events, initial):
    """States after each event, applied in time order. states[-1] is the final state (initial if no events)."""
    states, s = [], initial
    for e in sorted(events, key=lambda e: e["t"]):
        s = apply(task, s, e["event"])
        states.append(s)
    return states or [initial]


VISIBLE_MARGIN = 0.1    # at an event's ends nothing is visible yet (block inside the box, cups not lifted)


def visible(e, t, margin=VISIBLE_MARGIN):
    """True if time t falls in the middle (1 - 2*margin) of the event, where its object is visibly moving.
    Checked against the renders in stc/tests/test_core.py."""
    d = e["t_end"] - e["t_start"]
    return e["t_start"] + margin * d <= t <= e["t_end"] - margin * d


def gold_log(meta, frames=None):
    """Gold log for a clip. With `frames` (frame indices), only events with >=1 frame where the event is visible
    are kept -- never supervise events the frames don't show (proposal §11 step 1.5)."""
    fps, evs = meta["fps"], meta["events"]
    if frames is not None:
        evs = [e for e in evs if any(visible(e, i / fps) for i in frames)]
    events = [{"t": round((e["t_start"] + e["t_end"]) / 2, 1),
               "event": "rep" if meta["task"] == "repcount" else e["event"]} for e in evs]
    return {"events": events, "state": replay(meta["task"], events, initial_state(meta))[-1]}
