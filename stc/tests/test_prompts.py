"""Run from the repo root:  python -m pytest stc/tests -q"""
import json
import os
import sys
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import pilot_run as s0  # noqa: E402

from stc.model import prompts as P  # noqa: E402

SHELL_META = {"clip_id": "shell_x", "choices": ["left", "middle", "right"],
              "question": "Three identical cups are on a table. At the start, a red ball is shown under one cup. "
                          "The cups are then swapped several times. Where is the ball at the end of the video? "
                          "Answer with one word: left, middle, or right."}


def test_fixed_reproduces_stage0_text():
    q0, _, _ = s0.probe_question({"task": "box"}, {"event": "add"})
    assert P.box_probe("fixed", "a")[0] == q0
    q0, _, pairs = s0.probe_question({"task": "shell"}, {"event": "swap(left,middle)"})
    assert P.shell_probe("fixed", "a") == (q0, pairs)
    assert P.choice_question(SHELL_META, "fixed") == (SHELL_META["question"], SHELL_META["choices"])


def test_reversed():
    assert P.box_probe("reversed", "a")[0].endswith("Answer with one word: out or in.")
    assert P.shell_probe("reversed", "a")[1] == P.SHELL_PAIRS[::-1]
    assert P.choice_question(SHELL_META, "reversed")[0].endswith("Answer with one word: right, middle, or left.")


def test_random_is_seeded_permutation_and_balanced():
    assert P.shell_probe("random", "c|1") == P.shell_probe("random", "c|1")
    firsts = Counter()
    for i in range(3000):
        q, labels = P.shell_probe("random", f"clip{i}|0")
        assert sorted(labels) == sorted(P.SHELL_PAIRS)
        assert q.endswith(", ".join(labels) + ".")
        firsts[labels[0]] += 1
    assert all(900 < c < 1100 for c in firsts.values()), firsts       # each option first ~1/3 of the time


def test_enterleave_wording():
    q, labels = P.box_probe("fixed", "a", wording="enterleave")
    assert labels == ["in", "out"] and q.endswith("Answer with one word: entered or left.")


def test_real_generator_questions_rebuild():
    idx = os.path.join(REPO, "data", "gen_pilot", "index.jsonl")
    if not os.path.exists(idx):
        return
    for m in map(json.loads, open(idx)):
        if m["answer_type"] == "choice":
            assert P.choice_question(m, "fixed")[0] == m["question"]
