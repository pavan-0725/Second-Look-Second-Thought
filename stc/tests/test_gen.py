"""Run from the repo root:  python -m pytest stc/tests -q"""
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import gen_pilot as s0gen  # noqa: E402

from stc.core.replay import gold_log  # noqa: E402
from stc.gen import common, make_split, scene_box  # noqa: E402


def test_box_plain_matches_stage0():
    for seed in range(5):
        r0, ev0, q0, a0, *_ = s0gen.make_box(np.random.default_rng(seed), 10.0, 20.0, 6, (0.4, 1.0))
        r1, ev1, q1, a1, *_ = scene_box.make(np.random.default_rng(seed), 10.0, 20.0, 6, (0.4, 1.0), common.PLAIN)
        assert (ev0, q0, a0) == (ev1, q1, a1)
        for t in (0.0, ev0[0]["t_start"] + 0.1, ev0[-1]["t_end"] - 0.1, 19.9):
            assert np.array_equal(np.asarray(r0(t)), np.asarray(r1(t)))


def test_split_ranges_disjoint():
    used = []
    for name, (seed0, n, *_rest) in make_split.SPLITS.items():
        used.append((seed0, seed0 + n))
    used.sort()
    assert all(a[1] <= b[0] for a, b in zip(used, used[1:]))


def test_split_generation(tmp_path):
    make_split.make_split("box", "val", workers=2, limit=6, root=str(tmp_path))
    make_split.make_split("colorcups", "hard", workers=2, limit=4, root=str(tmp_path))
    box = [json.loads(l) for l in open(tmp_path / "gen_val_box" / "index.jsonl")]
    assert [len(m["events"]) for m in box] == [3, 4, 5, 6, 7, 8]                       # balanced event counts
    cups = [json.loads(l) for l in open(tmp_path / "gen_hard_colorcups" / "index.jsonl")]
    assert [len(m["events"]) for m in cups] == [9, 10, 11, 12]
    for m in box + cups:
        assert gold_log(m)["state"] == (int(m["answer"]) if m["task"] == "box" else m["answer"])
        d = tmp_path / f"gen_{m['split']}_{m['task']}" / m["clip_id"]
        assert len(os.listdir(d / "frames")) == 200 and np.load(d / "change.npy").shape == (199,)
