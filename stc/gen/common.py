"""Shared generator pieces: event scheduling, appearance randomization, writing a clip
(frames + change.npy + meta.json + index record).

Clip format = Stage 0's (proposal §6.4): frames_dir is relative to the index file, frames are 000000.jpg ... at fps.
"""
import json
import os

import numpy as np
from PIL import Image, ImageDraw

W, H = 448, 256            # multiples of 32 -> fixed visual-token count per frame
BG = (235, 235, 230)
TABLE = (200, 190, 170)
PLAIN = {"bg": BG, "table": TABLE, "dx": 0, "s": 1.0, "jitter": 0, "noise": 0.0, "quality": 90}


def schedule(rng, n_events, t0, t_end, dur_rng, min_gap):
    """Sample non-overlapping (start, end) event windows inside [t0, t_end] (same as Stage 0)."""
    durs = rng.uniform(*dur_rng, size=n_events)
    slack = (t_end - t0) - durs.sum() - min_gap * n_events
    if slack < 0:
        raise ValueError("events do not fit; lower n_events or durations")
    gaps = rng.dirichlet(np.ones(n_events + 1)) * slack + np.r_[min_gap * np.ones(n_events), 0]
    t, out = t0, []
    for d, g in zip(durs, gaps[:-1]):
        t += g
        out.append((round(t, 3), round(t + d, 3)))
        t += d
    return out


def sample_look(rng):
    """Appearance randomization (proposal §6.2, D13 default): background/table color, horizontal offset,
    object scale, color jitter, sensor noise, JPEG quality."""
    def jit(c, a):
        return tuple(int(np.clip(v + rng.integers(-a, a + 1), 0, 255)) for v in c)
    return {"bg": jit(BG, 25), "table": jit(TABLE, 30), "dx": int(rng.integers(-30, 31)),
            "s": float(rng.uniform(0.85, 1.15)), "jitter": 20, "noise": float(rng.uniform(0, 6)),
            "quality": int(rng.integers(70, 96))}


DX_KINDS = ("object", "flicker", "shake")


def sample_distractors(rng, duration, n_range=(3, 6), dur_rng=(0.4, 1.0)):
    """Distractor bursts (D13 test, 2026-12-03): motion that is not an event, timed like events, so the change
    score also fires off-event. Placed independently of the events (they may overlap them)."""
    out = []
    for ts, te in schedule(rng, int(rng.integers(n_range[0], n_range[1] + 1)), 0.3, duration - 0.3, dur_rng, 0.25):
        out.append({"kind": DX_KINDS[int(rng.integers(len(DX_KINDS)))], "t_start": ts, "t_end": te,
                    "x0": int(rng.integers(30, W - 30)), "dir": int(rng.choice([-1, 1])),
                    "gray": int(rng.integers(60, 200)), "seed": int(rng.integers(1 << 30))})
    return out


def apply_distractors(img, t, bursts, fps=10.0):
    """Draw the bursts active at time t on a rendered frame (the scene objects stay untouched except by
    flicker/shake, which act on the whole frame like a camera would)."""
    for b in bursts:
        if not b["t_start"] <= t < b["t_end"]:
            continue
        p = (t - b["t_start"]) / (b["t_end"] - b["t_start"])
        frame_rng = np.random.default_rng([b["seed"], int(round(t * fps))])
        if b["kind"] == "object":                      # a gray disc sliding along the bottom of the table
            x = b["x0"] + b["dir"] * 160 * (p - 0.5)
            g = b["gray"]
            ImageDraw.Draw(img).ellipse([x - 11, 231, x + 11, 253], fill=(g, g, g), outline=(30, 30, 30))
        elif b["kind"] == "flicker":                   # lighting flicker: brightness jumps frame to frame
            a = np.asarray(img, np.float32) * frame_rng.uniform(0.75, 1.25)
            img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        else:                                          # camera shake: whole frame shifted a few pixels
            dx, dy = (int(v) for v in frame_rng.integers(-6, 7, size=2))
            img = img.transform(img.size, Image.AFFINE, (1, 0, dx, 0, 1, dy), fillcolor=tuple(int(v) for v in
                                np.asarray(img)[H // 2, 2]))
    return img


def jitter_color(rng, c, a):
    return tuple(int(np.clip(v + rng.integers(-a, a + 1), 0, 255)) for v in c) if a else tuple(c)


def write_clip(out_dir, clip_id, render, n_frames, fps, look, rng, **meta):
    """Render every frame, add noise, save JPEGs and change.npy (mean |difference| of consecutive frames on
    downscaled grayscale, the change score of proposal §5.5) and meta.json. Returns the index record.
    If meta has "distractors" (bursts from sample_distractors), they are drawn on every frame before the noise."""
    fdir = os.path.join(out_dir, clip_id, "frames")
    os.makedirs(fdir, exist_ok=True)
    prev, change = None, []
    for f in range(n_frames):
        img = render(f / fps)
        if meta.get("distractors"):
            img = apply_distractors(img, f / fps, meta["distractors"], fps)
        if look["noise"] > 0:
            a = np.asarray(img, np.float32) + rng.normal(0, look["noise"], (H, W, 3))
            img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        img.save(os.path.join(fdir, f"{f:06d}.jpg"), quality=look["quality"])
        g = np.asarray(img.convert("L").resize((W // 4, H // 4)), np.float32)
        if prev is not None:
            change.append(float(np.abs(g - prev).mean()))
        prev = g
    np.save(os.path.join(out_dir, clip_id, "change.npy"), np.asarray(change, np.float32))
    rec = {"clip_id": clip_id, "source": "generator", "fps": fps, "n_frames": n_frames,
           "duration": n_frames / fps, "frames_dir": os.path.join(clip_id, "frames"), **meta}
    with open(os.path.join(out_dir, clip_id, "meta.json"), "w") as f:
        json.dump(rec, f, indent=1)
    return rec
