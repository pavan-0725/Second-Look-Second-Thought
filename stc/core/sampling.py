"""Frame selection for the budget conditions (proposal §7.2). u / r / o are Stage 0's (identical frames);
c = change-point: uniform-16 + the frames with the highest change score (training-free baseline 4).

  u<K>  K uniform frames                     r<K>  u16 + random extra frames up to K
  o<K>  u16 + frames at gold transitions     c<K>  u16 + change-point frames up to K
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import pilot_run as s0  # noqa: E402

from stc.core.change_score import frame_scores, segment_frames  # noqa: E402


def changepoint_extra(base, meta, k_total, rng):
    """u16 + frames at the moments of change (midpoints first; see change_score.segment_frames). If that gives fewer
    frames than the budget, the rest is random (as Stage 0's oracle_extra pads), so the frame count matches."""
    chosen = set(base) | set(segment_frames(frame_scores(meta), base, k_total - len(base)))
    return s0.random_extra(sorted(chosen), meta["n_frames"], k_total, rng)


def select(cond, meta, rng):
    if cond[0] == "c":
        return changepoint_extra(s0.uniform(meta["n_frames"], s0.BASE_K), meta, int(cond[1:]), rng)
    return s0.select(cond, meta, rng)
