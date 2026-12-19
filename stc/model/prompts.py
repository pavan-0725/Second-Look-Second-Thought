"""Multiple-choice prompts with controlled option order.

Stage 0 showed strong position bias (Qwen3-VL-2B picks the first or last listed option), so every
multiple-choice prompt lists its options in an order chosen here, seeded per item (proposal §9 rule 3).
In mode "fixed" every builder reproduces the Stage 0 prompt text exactly.
"""
import json
import os
import re
import zlib

import numpy as np

PROMPT_VERSION = "p1"
OVERVIEW_HEADER = ("The following frames are sampled from a video in time order. "
                   "Each frame is preceded by its timestamp.\n")                       # Stage 0 overview header
WINDOW_HEADER = ("The following frames are consecutive frames from a short moment of a video, "
                 "each preceded by its timestamp.\n")                                  # Stage 0 probe header
ANSWER_SUFFIX = "\nRespond with only the final answer, in the form 'Answer: <answer>'."  # Stage 0 SUFFIX
ORDER_MODES = ("fixed", "reversed", "random")


def order_options(options, mode, item_id, seed=0):
    """Display order of `options`: as given, reversed, or a seeded shuffle per (seed, item_id)."""
    options = list(options)
    if mode == "fixed":
        return options
    if mode == "reversed":
        return options[::-1]
    if mode == "random":
        rng = np.random.default_rng(zlib.crc32(f"{seed}|{item_id}|order".encode()))
        return [options[i] for i in rng.permutation(len(options))]
    raise ValueError(f"unknown order mode {mode!r}")


# ----------------------------------------------------------------------------- box probe
# wording -> (question stem, {canonical label: word shown to the model})
BOX_WORDINGS = {
    "inout": ("These frames show a short moment from a video in which blocks are put into or taken out "
              "of an opaque box. During this moment, was a block put into the box or taken out of it? "
              "Answer with one word: ", {"in": "in", "out": "out"}),
    "enterleave": ("These frames show a short moment from a video in which blocks enter or leave "
                   "an opaque box. During this moment, did a block enter the box or leave it? "
                   "Answer with one word: ", {"in": "entered", "out": "left"}),
}


def box_probe(mode, item_id, wording="inout", seed=0):
    """Returns (question, labels in display order). Labels are canonical: 'in' / 'out'."""
    stem, words = BOX_WORDINGS[wording]
    labels = order_options(["in", "out"], mode, item_id, seed)
    return stem + f"{words[labels[0]]} or {words[labels[1]]}.", labels


# ----------------------------------------------------------------------------- shell probe
SHELL_PAIRS = ["left-middle", "middle-right", "left-right"]
SHELL_PROBE_STEM = ("These frames show a short moment from a video in which two of three identical cups swap "
                    "positions. Which two positions swapped? Answer with one of: ")


def shell_probe(mode, item_id, seed=0):
    """Returns (question, labels in display order)."""
    labels = order_options(SHELL_PAIRS, mode, item_id, seed)
    return SHELL_PROBE_STEM + ", ".join(labels) + ".", labels


# ----------------------------------------------------------------------------- colored-cups probe
CUP_COLORS = ["red", "green", "blue"]
COLORCUPS_PROBE_STEM = ("These frames show a short moment from a video in which a yellow ball is moved between "
                        "three cups of different colors. Which cup did the ball move into? Answer with one word: ")


def colorcups_probe(mode, item_id, seed=0):
    """Returns (question, labels in display order). Gold = destination cup color (chance 1/3)."""
    labels = order_options(CUP_COLORS, mode, item_id, seed)
    return COLORCUPS_PROBE_STEM + ", ".join(labels[:-1]) + ", or " + labels[-1] + ".", labels


# ----------------------------------------------------------------------------- final answer
def choice_question(meta, mode, seed=0):
    """Rebuild a generator multiple-choice question ('... Answer with one word: a, b, or c.')
    with its options in display order. Returns (question, labels in display order)."""
    marker = "Answer with one word: "
    if marker not in meta["question"]:
        raise ValueError(f"{meta['clip_id']}: question has no '{marker}' clause")
    stem = meta["question"].rsplit(marker, 1)[0]
    labels = order_options(meta["choices"], mode, meta["clip_id"], seed)
    return stem + marker + listing(labels) + ".", labels


def listing(words):
    """'a or b' / 'a, b, or c' (Stage 0 style)."""
    words = list(words)
    return " or ".join(words) if len(words) == 2 else ", ".join(words[:-1]) + ", or " + words[-1]


# ----------------------------------------------------------------------------- frames -> chat content
def frames_content(header, frames, fps, frames_dir, text):
    """Timestamped images interleaved with text (proposal §5.1). Returns (content, image paths)."""
    content, paths = [{"type": "text", "text": header}], []
    for i in frames:
        content += [{"type": "text", "text": f"t={i / fps:.1f}s"}, {"type": "image"}]
        paths.append(os.path.join(frames_dir, f"{i:06d}.jpg"))
    content.append({"type": "text", "text": "\n" + text})
    return content, paths


# ----------------------------------------------------------------------------- transition log (proposal §5.2)
def log_prompt(task, mode, item_id, seed=0, action=None, question=None):
    """Instruction asking for the JSON transition log, then the answer. Returns (text, answer labels or None).
    repcount (step 3.2, zero-shot; added after the freeze, box / colored-cups text unchanged): `action` names the
    exercise. `question` (step 3.5b, VSTAT counting questions; added after the freeze, other text unchanged): the
    benchmark question; every occurrence of the counted event is logged as a 'rep' event and replay counts them."""
    if task == "repcount" and question:
        return (f"Question: {question.strip()}\nList every occurrence of the event this question counts that you can "
                'see in the frames as JSON: {"events": [{"t": <seconds>, "event": "rep"}, ...], '
                '"state": <number of occurrences at the end>}. '
                "Then give the final answer on a new line, in the form 'Answer: <integer>'."), None
    if task == "repcount":
        return (f"A person repeats an exercise ({action or 'an action'}). List every completed repetition you can "
                'see in the frames as JSON: {"events": [{"t": <seconds>, "event": "rep"}, ...], '
                '"state": <number of repetitions at the end>}. '
                "Then give the final answer on a new line, in the form 'Answer: <integer>'."), None
    if task == "box":
        return ("Blocks are put into or taken out of an opaque box, which starts empty. List every event you can "
                'see in the frames as JSON: {"events": [{"t": <seconds>, "event": "add" or "remove"}, ...], '
                '"state": <number of blocks in the box at the end>}. '
                "Then give the final answer on a new line, in the form 'Answer: <integer>'."), None
    if task == "colorcups":
        labels = order_options(CUP_COLORS, mode, f"{item_id}|log", seed)
        return ("Three cups of different colors (red, green, blue) stand on a table. At the start, a yellow ball is "
                "shown under one cup; then the ball is moved from cup to cup. List what you can see in the frames "
                'as JSON: {"start": <color of the cup holding the ball at the start>, "events": [{"t": <seconds>, '
                '"event": "move(<from color>-><to color>)"}, ...], "state": <color of the cup holding the ball at '
                f"the end>}}. Then give the final answer on a new line, in the form 'Answer: <{listing(labels)}>'."
                ), labels
    raise ValueError(task)


def log_target(task, log, initial):
    """SFT target for a log prompt: compact JSON, then the answer (= the log's replayed state)."""
    obj = ({"start": initial} if task == "colorcups" else {})
    obj.update({"events": log["events"], "state": log["state"]})
    return json.dumps(obj) + f"\nAnswer: {log['state']}"


# ----------------------------------------------------------------------------- verify(t) (proposal §5.4)
# (task, wording) -> (question stem, {label: word shown}, {label: regex accepted in the reply})
VERIFY = {
    ("box", "inout"): (
        "These frames show a short moment from a video in which blocks may be put into or taken out of an opaque "
        "box. During this moment, was a block put into the box, taken out of it, or neither? Answer with one word: ",
        {"in": "in", "out": "out", "none": "none"},
        {"in": r"in|into", "out": r"out", "none": r"none|neither|nothing"}),
    ("box", "enterleave"): (
        "These frames show a short moment from a video in which blocks may enter or leave an opaque box. During "
        "this moment, did a block enter the box, leave it, or neither? Answer with one word: ",
        {"in": "entered", "out": "left", "none": "none"},
        {"in": r"enter\w*", "out": r"left|leave\w*", "none": r"none|neither|nothing"}),
    ("colorcups", None): (
        "These frames show a short moment from a video in which a yellow ball may be moved between three cups of "
        "different colors (red, green, blue). If the ball moved into a cup during this moment, answer with that "
        "cup's color; if it did not move, answer none. Answer with one word: ",
        {c: c for c in CUP_COLORS + ["none"]},
        {**{c: c for c in CUP_COLORS}, "none": r"none|neither|nothing"}),
}


def verify_spec(task, wording):
    return VERIFY[(task, wording if task == "box" else None)]


def verify_prompt(task, mode, item_id, wording="inout", seed=0):
    """Local question about a window, including 'none'. Returns (text, labels in display order).
    (The D17 gate's 2/3-way probe uses the Stage 0 probe prompts: box_probe / colorcups_probe.)"""
    stem, words, _ = verify_spec(task, wording)
    labels = order_options(list(words), mode, f"{item_id}|verify", seed)
    return stem + listing(words[l] for l in labels) + ".", labels


def parse_label(raw, task, wording, labels):
    """First option mentioned in the answer part of the reply, as a canonical label (None if no option found)."""
    tail = raw.split("Answer:")[-1] if "Answer:" in raw else raw
    _, _, pats = verify_spec(task, wording)
    hits = [(m.start(), l) for l in labels for m in [re.search(rf"\b(?:{pats[l]})\b", tail, re.I)] if m]
    return min(hits)[1] if hits else None
