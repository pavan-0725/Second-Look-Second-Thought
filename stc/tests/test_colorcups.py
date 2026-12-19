"""Run from the repo root:  python -m pytest stc/tests -q"""
import numpy as np

from stc.gen import scene_colorcups as S
from stc.model import prompts as P


def _clip(seed):
    rng = np.random.default_rng([seed, 1])
    return S.make(rng, 10.0, 20.0, int(rng.integers(3, 9)), (0.4, 1.0))


def _yellow(img):
    a = np.asarray(img).astype(int)
    return int(((a[..., 0] > 220) & (a[..., 1] > 170) & (a[..., 2] < 80)).sum())


def test_events_chain_and_answer():
    for seed in range(50):
        _, events, q, ans, atype, choices, transcript, extra = _clip(seed)
        assert events[0]["before"] == extra["initial"]
        for a, b in zip(events, events[1:]):
            assert a["after"] == b["before"] and a["t_end"] < b["t_start"]
        for e in events:
            assert e["before"] != e["after"] and e["event"] == f"move({e['before']}->{e['after']})"
        assert ans == events[-1]["after"] and atype == "choice" and choices == S.NAMES
        assert sorted(extra["cup_order"]) == sorted(S.NAMES)
        assert P.choice_question({"clip_id": "x", "question": q, "choices": choices}, "fixed")[0] == q


def test_ball_visible_only_when_shown():
    render, events, *_ = _clip(3)
    assert _yellow(render(0.5)) > 100                                  # reveal: ball under the lifted cup
    e = events[0]
    assert _yellow(render((e["t_start"] + e["t_end"]) / 2)) > 100      # mid-transfer
    rest = (S.REVEAL_END + 0.3 + e["t_start"]) / 2 if e["t_start"] > S.REVEAL_END + 0.5 else None
    if rest:
        assert _yellow(render(rest)) == 0                              # all cups down: hidden


def test_colorcups_probe_options():
    q, labels = P.colorcups_probe("fixed", "a")
    assert labels == P.CUP_COLORS and q.endswith("Answer with one word: red, green, or blue.")
