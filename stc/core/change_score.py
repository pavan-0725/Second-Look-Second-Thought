"""Change score (proposal §5.5, D6-A): frame differences cached per clip as change.npy by the generator.

change.npy[i] = mean |difference| between frames i and i+1 (downscaled grayscale). Here every frame f gets
score[f] = change from f-1 to f minus the clip's noise floor (median + 3 robust SDs, i.e. 3 * 1.4826 * MAD; the
noise level varies per clip), clipped at 0. Colored cups: the opening reveal (ball shown under its first cup) is
not an event and is zeroed -- the log's "start" field explains it.
On clean v1 clips this separates perfectly (120 val clips, 2026-12-03): every event has a positive score and no
frame outside an event does -- which is why change-point sampling is near-oracle there (proposal §10.5).
"""
import functools
import os

import numpy as np

from stc.gen.scene_colorcups import REVEAL_END

N_WINDOWS = 8          # search candidates: the video split into 8 equal windows (proposal §5.4)
EXPLAIN = 0.6          # change within this many seconds of a logged event counts as explained by it
FLOOR_SDS = 3.0        # noise floor = median + 3 robust SDs


@functools.lru_cache(maxsize=4096)
def _scores(change_path, task, fps):
    c = np.load(change_path).astype(np.float64)
    s = np.r_[0.0, c]
    med = np.median(s)
    s = np.maximum(0.0, s - (med + FLOOR_SDS * 1.4826 * np.median(np.abs(s - med))))
    if task == "colorcups":
        s[: int(np.ceil((REVEAL_END + 0.1) * fps)) + 1] = 0.0
    s.setflags(write=False)
    return s


def frame_scores(meta):
    """Per-frame change score (length n_frames). `meta` as loaded by eval_val.load_index (absolute frames_dir)."""
    path = os.path.join(os.path.dirname(meta["frames_dir"].rstrip("/")), "change.npy")
    return _scores(path, meta["task"], float(meta["fps"]))


def unexplained(meta, events, explain=EXPLAIN):
    """Change not yet accounted for by the log: zero within `explain` s of a logged event."""
    s = frame_scores(meta).copy()
    t = np.arange(len(s)) / meta["fps"]
    for e in events:
        try:
            s[np.abs(t - float(e["t"])) <= explain] = 0.0
        except (KeyError, TypeError, ValueError):
            continue
    return s


def windows(meta, n=N_WINDOWS):
    """[(start_s, end_s)] of n equal windows covering the clip."""
    d = meta["n_frames"] / meta["fps"]
    return [(round(d * i / n, 3), round(d * (i + 1) / n, 3)) for i in range(n)]


def window_frames(meta, w):
    fps = meta["fps"]
    return list(range(int(round(w[0] * fps)), min(meta["n_frames"], int(round(w[1] * fps)))))


def segments(s):
    """Moments of change: maximal runs of frames with s > 0, as (first, last) frame, strongest (summed) first.
    s[f] is the change from f-1 to f, so the motion spans frames first-1 .. last."""
    runs, start = [], None
    for f, v in enumerate(np.r_[s, 0.0]):
        if v > 0 and start is None:
            start = f
        elif v <= 0 and start is not None:
            runs.append((start, f - 1))
            start = None
    return sorted(runs, key=lambda r: -float(s[r[0]: r[1] + 1].sum()))


def segment_frames(s, taken, k, fracs=(0.5, 0.25, 0.75)):
    """Up to k new frames: the midpoint of every moment of change (strongest first), then its quarter points.
    Peaks alone are not enough: in colored cups the change peaks when the cups lift and land, at the event's ends,
    where the ball is not visible yet (found 2026-12-03)."""
    taken, out = set(taken), []
    runs = segments(s)
    for frac in fracs:
        for a, b in runs:
            f = int(round((a - 1) + frac * (b - (a - 1))))
            if len(out) < k and f not in taken:
                out.append(f)
                taken.add(f)
    return out


def window_scores(meta, frames, events):
    """Unexplained change at frames not yet sampled, summed per window, in window order."""
    s = unexplained(meta, events)
    s[list(frames)] = 0.0
    return [float(s[window_frames(meta, w)].sum()) for w in windows(meta)]
