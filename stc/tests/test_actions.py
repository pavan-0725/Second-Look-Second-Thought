"""Run from the repo root:  python -m pytest stc/tests -q
Step 2.1: actions on real generated clips with the dry-run runner (it returns the observable gold log, and the
gold label for verify windows), so every action behaves like a perfect-perception model."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import pilot_run as s0  # noqa: E402

from stc.core import actions as A  # noqa: E402
from stc.core import change_score as CS  # noqa: E402
from stc.core import sampling  # noqa: E402
from stc.gen import make_split  # noqa: E402
from stc.model.runner import Runner  # noqa: E402

DRY = Runner(dry_run=True)


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    root = tmp_path_factory.mktemp("gen")
    out = {}
    for scene in ("box", "colorcups"):
        metas = []
        for k in range(3):                                        # val seeds 3500-3502
            rec = make_split.gen_one((scene, "val", k, str(root / f"gen_val_{scene}")))
            rec["frames_dir"] = str(root / f"gen_val_{scene}" / rec["frames_dir"])
            metas.append(rec)
        out[scene] = metas
    return out


def test_change_score_finds_events(clips):
    for scene, metas in clips.items():
        for m in metas:
            s = CS.frame_scores(m)
            inside = np.zeros(len(s), bool)
            for e in m["events"]:
                inside[int(e["t_start"] * m["fps"]): int(np.ceil(e["t_end"] * m["fps"])) + 1] = True
            assert s[inside].sum() > 0.9 * s.sum(), (scene, m["clip_id"])       # change = events, not noise
            if scene == "colorcups":
                assert s[: int(m["fps"] * 1.5)].sum() == 0                      # the opening reveal is masked


def test_logged_events_explain_change(clips):
    for m in clips["box"]:
        h0 = A.overview(DRY, m, [])
        h_all = A.History(m, [], {"events": [{"t": (e["t_start"] + e["t_end"]) / 2, "event": e["event"]}
                                             for e in m["events"]]})
        assert sum(CS.window_scores(m, [], h_all.events)) < 0.1 * sum(CS.window_scores(m, [], h0.events))


def test_search_adds_frames_in_window_and_branches(clips):
    for scene, metas in clips.items():
        for m in metas:
            h0 = A.overview(DRY, m, s0.uniform(m["n_frames"], 16))
            cands = A.candidates(h0)
            kinds = [k for k, _ in cands]
            assert kinds[-2:] == ["replay", "stop"] and kinds.count("search") <= 3
            assert kinds.count("verify") in (len(h0.events), len(h0.events) + 1)
            w = next(a for k, a in cands if k == "search" and a != "cp")
            h1 = A.search(DRY, h0, w)
            added = h1.steps[-1]["added_frames"]
            assert len(added) == A.K_SEARCH and not set(added) & set(h0.frames)
            assert all(w[0] * m["fps"] <= f < w[1] * m["fps"] for f in added)
            assert h1.frames == sorted(set(h0.frames) | set(added)) and len(h0.frames) == 16   # h0 untouched
            o0, o1 = A.outcome(h0), A.outcome(h1)
            assert o1["vis_coverage"] >= o0["vis_coverage"] and o1["calls"] == 2


def test_searches_target_unseen_events(clips):
    for scene, metas in clips.items():
        for m in metas:
            h0 = A.overview(DRY, m, s0.uniform(m["n_frames"], 16))
            unseen = [e for e in m["events"] if not any(A.visible(e, f / m["fps"]) for f in h0.frames)]
            cands = [a for k, a in A.candidates(h0) if k == "search"]
            if not unseen:
                continue
            assert cands[0] == "cp"
            h1 = A.search(DRY, h0, "cp")                         # change points: every unseen event gets seen
            assert A.outcome(h1)["vis_coverage"] == 1.0 and A.outcome(h1)["A"] == 1, (scene, m["clip_id"])
            w = cands[1]                                        # top window holds an unseen event
            assert any(w[0] <= (e["t_start"] + e["t_end"]) / 2 < w[1] for e in unseen), (scene, m["clip_id"])


def test_no_search_when_log_explains_all_change(clips):
    for m in clips["box"]:
        full = {"events": [{"t": round((e["t_start"] + e["t_end"]) / 2, 1), "event": e["event"]} for e in m["events"]],
                "state": int(m["answer"])}
        kinds = [k for k, _ in A.candidates(A.History(m, s0.uniform(m["n_frames"], 16), full, m["answer"]))]
        assert "search" not in kinds and kinds.count("verify") == len(m["events"])


def test_merge_verify():
    ev = [{"t": 2.3, "event": "add"}, {"t": 5.2, "event": "add"}]
    assert A.merge_verify("box", ev, 0, 5.0, "out") == [{"t": 2.3, "event": "add"}, {"t": 5.2, "event": "remove"}]
    assert A.merge_verify("box", ev, 0, 5.0, "none") == [{"t": 2.3, "event": "add"}]
    assert A.merge_verify("box", ev, 0, 8.0, "in")[-1] == {"t": 8.0, "event": "add"}
    assert A.merge_verify("box", ev, 0, 5.0, None) == ev                         # unparsed: log unchanged
    cups = [{"t": 3.0, "event": "move(red->blue)"}]
    assert A.merge_verify("colorcups", cups, "red", 6.0, "green")[-1] == {"t": 6.0, "event": "move(blue->green)"}
    assert A.merge_verify("colorcups", cups, "red", 3.1, "green") == [{"t": 3.0, "event": "move(red->green)"}]
    assert A.merge_verify("colorcups", cups, "red", 6.0, "blue") == cups                 # already there
    missed = [{"t": 3.0, "event": "move(green->blue)"}]          # the red->green move before it was missed
    assert A.merge_verify("colorcups", missed, "red", 3.1, "blue") == missed            # confirmed move kept as is


def test_verify_and_replay(clips):
    m = clips["box"][0]
    e = m["events"][0]
    t = round((e["t_start"] + e["t_end"]) / 2, 1)
    wrong = {"events": [{"t": t, "event": "remove" if e["event"] == "add" else "add"}], "state": 0}
    h = A.History(m, s0.uniform(m["n_frames"], 16), wrong, "0")
    h1 = A.verify(DRY, h, t)
    assert h1.events[0]["event"] == e["event"] and h1.steps[-1]["label"] in ("in", "out")
    # replay fixes a stated answer that disagrees with the log
    good = {"events": [{"t": 1.0, "event": "add"}, {"t": 2.0, "event": "add"}], "state": 1}
    assert A.replay(A.History(m, [], good, "1")).answer == "2"


def test_changepoint_baseline(clips):
    for scene, metas in clips.items():
        for m in metas:
            f = sampling.select("c24", m, np.random.default_rng(0))
            assert len(f) == 24 and set(s0.uniform(m["n_frames"], 16)) <= set(f)
            assert sampling.select("u16", m, None) == s0.uniform(m["n_frames"], 16)
