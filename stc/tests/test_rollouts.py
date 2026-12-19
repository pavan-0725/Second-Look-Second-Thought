"""Run from the repo root:  python -m pytest stc/tests -q
Step 2.3: rollouts with the dry-run runner (perfect perception) on generated val clips."""
import json

import numpy as np
import pytest

from stc.controller import rollouts as RO
from stc.core import actions as A
from stc.gen import make_split
from stc.model.runner import Runner

DRY = Runner(dry_run=True)


class Counting:
    """Dry-run runner that counts model calls."""
    def __init__(self):
        self.n = 0

    def __call__(self, *a, **k):
        self.n += 1
        return DRY(*a, **k)


@pytest.fixture(scope="module")
def metas(tmp_path_factory):
    root = tmp_path_factory.mktemp("gen")
    out = []
    for scene in ("box", "colorcups"):
        for k in range(2):
            rec = make_split.gen_one((scene, "val", k, str(root / scene), True))      # distractor version
            rec["frames_dir"] = str(root / scene / rec["frames_dir"])
            out.append(rec)
    return out


def run(meta, runner, done):
    rows = []
    def emit(m, rec):
        rec = json.loads(json.dumps({"clip_id": m["clip_id"], "task": m["task"], **rec}))   # must be JSON-safe
        rows.append(rec)
        return rec
    RO.rollout_clip(meta, runner, done, emit, 0.3, "inout")
    return rows


def test_every_candidate_once_and_resume(metas):
    for m in metas:
        r1, done = Counting(), {}
        rows = run(m, r1, done)
        hist = [r for r in rows if r["kind"] == "hist"]
        acts = [r for r in rows if r["kind"] == "action"]
        assert len(hist) == 1
        h0 = RO.hist_from_record(m, hist[0], "inout")
        cands = A.candidates(h0)
        assert [(r["action"], json.dumps(r["arg"])) for r in acts] == [(k, json.dumps(a)) for k, a in cands]
        assert r1.n == 1 + sum(k in ("search", "verify") for k, _ in cands)       # overview + one call per action
        r2 = Counting()
        assert run(m, r2, done) == [] and r2.n == 0                                 # resume: nothing re-run


def test_delta_and_perfect_perception(metas):
    for m in metas:
        acts = [r for r in run(m, DRY, {}) if r["kind"] == "action"]
        for r in acts:
            assert r["delta"] == pytest.approx(0.3 * (r["Aa"] - r["A0"]) + 0.7 * (r["Ea"] - r["E0"]))
            assert r["calls_added"] == (1 if r["action"] in ("search", "verify") else 0)
            if r["action"] == "stop":
                assert r["delta"] == 0
            if r["action"] == "replay":     # dry run: stated = replay, so replay changes nothing (verify / search
                assert r["Aa"] == r["A0"]   # CAN break a right-by-luck answer, e.g. a missed add + missed remove)


def test_features(metas):
    from stc.controller import features as FT
    for m in metas:
        rows = run(m, DRY, {})
        h0 = next(r for r in rows if r["kind"] == "hist")
        types = set()
        for r in (r for r in rows if r["kind"] == "action"):
            x, t = FT.action_features(m, h0, r)
            assert len(x) == len(FT.NAMES) and all(np.isfinite(x))
            assert sum(x[FT.NAMES.index(f"is_{k}")] for k in FT.TYPES) == 1
            types.add(t)
            if t in ("replay", "stop"):
                assert x[FT.NAMES.index("a_change_raw")] == 0
            if t == "verify_logged":
                assert x[FT.NAMES.index("a_logged_in")] >= 1 and x[FT.NAMES.index("a_dist_logged")] < 0.7
        assert {"replay", "stop"} <= types


def test_depth2_rebuild_and_verify_all_reuses_calls(metas):
    from stc.controller import depth2 as D2
    for m in metas:
        rows = run(m, DRY, {})
        h0rec = next(r for r in rows if r["kind"] == "hist")
        srec = next((r for r in rows if r["action"] == "search" and r["arg"] == "cp"), None)
        if srec is None:
            continue
        _, h1 = D2.h1_from_records(m, h0rec, srec, "inout")          # exits if the stored outcome is not reproduced
        out, done = [], {}
        def emit(mm, rec):
            rec = json.loads(json.dumps({"clip_id": mm["clip_id"], "task": mm["task"], **rec}))
            out.append(rec)
            return rec
        r1 = Counting()
        D2.depth2_clip(m, h0rec, srec, r1, done, emit, 0.3, "inout")
        verifies = {json.dumps(r["arg"]) for r in out if r.get("action") == "verify"}
        assert r1.n == len(verifies)                                   # verify_all made no extra calls
        va = next(r for r in out if r.get("action") == "verify_all")
        assert [t for t, _ in va["labels"]] == D2.logged_times(h1)
        r2 = Counting()
        D2.depth2_clip(m, h0rec, srec, r2, done, emit, 0.3, "inout")
        assert r2.n == 0                                               # resume
