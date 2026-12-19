"""Step 2.4 (proposal §5.7): features of (history h0, candidate action) for the controller, computed from the stored
rollout records and the clip's change.npy -- nothing here needs the model.

Not available: the answer token probability (the runner returns text only) and the remaining budget (depth 1).
"""
import numpy as np

from stc.core import change_score as CS

TYPES = ("search_cp", "search_window", "verify_logged", "verify_change", "replay", "stop")
NAMES = (["scene_colorcups", "n_logged", "parse_ok", "consistent", "stated_missing", "min_gap_logged",
          "unexpl_total", "unexpl_max", "unexpl_segments", "unexpl_unseen"]
         + [f"is_{t}" for t in TYPES]
         + ["a_change_raw", "a_change_unexpl", "a_logged_in", "a_dist_logged", "a_time"])
FAR = 20.0                       # "no logged event" distance (clip length)


def action_type(row, h0):
    """search_cp / search_window / verify_logged (at a logged event) / verify_change / replay / stop."""
    if row["action"] == "search":
        return "search_cp" if row["arg"] == "cp" else "search_window"
    if row["action"] == "verify":
        return "verify_logged" if any(abs(t - row["arg"]) < 0.051 for t in logged_times(h0)) else "verify_change"
    return row["action"]


def logged_times(h0):
    out = []
    for e in (h0.get("log") or {}).get("events", []):
        try:
            out.append(float(e["t"]))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def history_features(meta, h0):
    ts = sorted(logged_times(h0))
    events = (h0.get("log") or {}).get("events", [])
    u = CS.unexplained(meta, events)
    return {"scene_colorcups": float(meta["task"] == "colorcups"), "n_logged": len(ts),
            "parse_ok": float(bool(h0["parse_ok"])), "consistent": float(h0["stated"] == h0["replayed"]),
            "stated_missing": float(h0["stated"] is None),
            "min_gap_logged": float(np.min(np.diff(ts))) if len(ts) > 1 else FAR,
            "unexpl_total": float(u.sum()), "unexpl_max": float(u.max()), "unexpl_segments": len(CS.segments(u)),
            "unexpl_unseen": float(sum(CS.window_scores(meta, h0["frames"], events)))}


def region(meta, row):
    """Frames the action looks at (search_cp: the whole clip; replay / stop: none)."""
    fps, n = meta["fps"], meta["n_frames"]
    if row["action"] == "search":
        return list(range(n)) if row["arg"] == "cp" else CS.window_frames(meta, row["arg"])
    if row["action"] == "verify":
        t = row["arg"]
        return list(range(max(0, int(round((t - 0.6) * fps))), min(n, int(round((t + 0.6) * fps)) + 1)))
    return []


def action_features(meta, h0, row, hist=None):
    """Feature dict of one (h0, action) row, in NAMES order. `hist`: precomputed history_features (speed)."""
    f = dict(hist or history_features(meta, h0))
    typ = action_type(row, h0)
    for t in TYPES:
        f[f"is_{t}"] = float(typ == t)
    fr = region(meta, row)
    fps, ts = meta["fps"], logged_times(h0)
    raw, u = CS.frame_scores(meta), CS.unexplained(meta, (h0.get("log") or {}).get("events", []))
    centre = (np.mean(fr) / fps) if fr else None
    f["a_change_raw"] = float(raw[fr].sum()) if fr else 0.0
    f["a_change_unexpl"] = float(u[fr].sum()) if fr else 0.0
    f["a_logged_in"] = float(sum(fr[0] / fps <= t <= fr[-1] / fps for t in ts)) if fr else 0.0
    f["a_dist_logged"] = float(min(abs(t - centre) for t in ts)) if fr and ts and row["arg"] != "cp" else FAR
    f["a_time"] = float(centre) / meta["duration"] if fr and row["arg"] != "cp" else 0.5
    return [f[k] for k in NAMES], typ
