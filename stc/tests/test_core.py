"""Run from the repo root:  python -m pytest stc/tests -q"""
from stc.core import metrics as M
from stc.core import replay as R
from stc.model.parse import parse_log

BOX = {"task": "box", "fps": 10.0, "events": [
    {"t_start": 2.0, "t_end": 2.6, "event": "add"}, {"t_start": 5.0, "t_end": 5.5, "event": "add"},
    {"t_start": 9.0, "t_end": 9.8, "event": "remove"}]}
CUPS = {"task": "colorcups", "fps": 10.0, "initial": "red", "events": [
    {"t_start": 3.0, "t_end": 3.8, "event": "move(red->blue)"}, {"t_start": 7.0, "t_end": 7.5, "event": "move(blue->green)"}]}


def test_replay():
    assert R.replay("box", [{"t": 5, "event": "remove"}, {"t": 1, "event": "add"}, {"t": 2, "event": "add"}], 0) == [1, 2, 1]
    assert R.replay("box", [], 0) == [0]
    assert R.replay("colorcups", [{"t": 1, "event": "move(red->blue)"}, {"t": 2, "event": "move(blue -> green)"}], "red") == ["blue", "green"]
    assert R.replay("colorcups", [{"t": 1, "event": "garbage"}], "red") == ["red"]


def test_gold_log_observable_only():
    assert R.gold_log(BOX) == {"events": [{"t": 2.3, "event": "add"}, {"t": 5.2, "event": "add"},
                                          {"t": 9.4, "event": "remove"}], "state": 1}
    # frames 21 (2.1 s) and 92 (9.2 s) see events 1 and 3 only
    assert R.gold_log(BOX, frames=[0, 21, 40, 92]) == {"events": [{"t": 2.3, "event": "add"},
                                                                  {"t": 9.4, "event": "remove"}], "state": 0}
    assert R.gold_log(CUPS)["state"] == "green"
    assert R.gold_log(CUPS, frames=[0, 35])["state"] == "blue"


def test_parse_log():
    log, how = parse_log('Sure. {"events": [{"t": 3.2, "event": "add"}, {"t": "7.9", "event": "remove"}], "state": 0}\nAnswer: 0')
    assert how == "json" and log == {"events": [{"t": 3.2, "event": "add"}, {"t": 7.9, "event": "remove"}], "state": 0}
    log, how = parse_log('{"events": [{"t": 4.0, "event": "move(red -> blue)"}], "state": "blue"}')
    assert log["events"][0]["event"] == "move(red->blue)"
    log, how = parse_log("t=3.2s: add\nt=7.9s: remove\nAnswer: 0")
    assert how == "regex" and [e["event"] for e in log["events"]] == ["add", "remove"]
    assert parse_log("I cannot tell.") == (None, None)
    assert parse_log('{"events": "none"} {"events": []}')[0] == {"events": [], "state": None}
    log, _ = parse_log('{"start": "Red", "events": [], "state": "red"}\nAnswer: red')     # colored cups keeps start
    assert log["start"] == "red" and R.replay("colorcups", log["events"], log["start"]) == ["red"]


def test_visible_matches_renders():
    """Inside the visible part of every event the frame differs from the 'nothing happening' frame
    (box: just after the event; cups: at its start, before the cups lift)."""
    import numpy as np
    from stc.gen import common, scene_box, scene_colorcups
    for make, scene in ((scene_box.make, "box"), (scene_colorcups.make, "colorcups")):
        for seed in range(15):
            rng = np.random.default_rng([seed, 9])
            look = common.sample_look(rng)
            render, events, *_ = make(rng, 10.0, 20.0, 6, (0.4, 1.0), look)
            for e in events:
                still = np.asarray(render(e["t_end"] + 1e-3 if scene == "box" else e["t_start"]))
                for t in np.linspace(e["t_start"], e["t_end"], 41):
                    if R.visible(e, t):
                        assert np.abs(np.asarray(render(t)).astype(int) - still).sum() > 0, (scene, seed, e, t)


def test_prf_and_ned():
    gold = BOX["events"]
    assert M.prf([{"t": 2.3, "event": "add"}, {"t": 5.2, "event": "add"}, {"t": 9.4, "event": "remove"}], gold) == (1, 1, 1)
    p, r, f = M.prf([{"t": 2.3, "event": "add"}, {"t": 2.4, "event": "add"}], gold)    # one match only
    assert (p, round(r, 3)) == (0.5, 0.333)
    assert M.prf([{"t": 9.4, "event": "add"}], gold)[2] == 0                            # wrong type
    assert M.prf([{"t": 11.5, "event": "remove"}], gold, tau=1.0)[0] == 0              # outside window + tau
    assert M.prf([], []) == (1.0, 1.0, 1.0)
    assert M.ned([1, 2, 1], [1, 2, 1]) == 0 and M.ned([1, 2], [1, 2, 3]) == 1 / 3 and M.ned([], [1]) == 1


def test_parse_answer_strict():
    from stc.experiments.eval_val import parse_answer
    cups = {"answer_type": "choice", "choices": ["red", "green", "blue"]}
    assert parse_answer("step 9: ball in green.\nAnswer: blue", cups) == "blue"
    assert parse_answer("the ball starts under red ... the ball is in the **blue** cup", cups) is None   # cut off
    assert parse_answer("Answer: three", {"answer_type": "number", "choices": None}) == "3"


def test_rescue_bare_answers():
    rec = lambda raw, pred, answer: {"raw": raw, "pred": pred, "answer": answer, "correct": pred == answer, "abs_err": None}
    got = M.rescue_bare_answers([rec("1", None, "1"), rec("3.", None, "1"), rec("Red", None, "red"),
                                 rec("the ball is in the red cup", None, "red"), rec("Answer: 2", "2", "1")])
    assert [r["correct"] for r in got] == [True, False, True, False, False]
    assert got[1]["abs_err"] == 2 and got[3]["pred"] is None and got[4]["pred"] == "2"


def test_balanced_and_bootstrap():
    assert M.balanced_accuracy(["a", "a", "a", "b"], ["a", "a", "a", "a"]) == 50.0
    m, lo, hi = M.paired_bootstrap([1, 1, 1, 0], [0, 0, 1, 0])
    assert m == 50.0 and lo <= m <= hi
