"""Box counter (Stage 0 scene, ported to generator v1 with appearance randomization).

Blocks enter an opaque box from the top-left (add) or leave to the top-right (remove); the box starts empty and
is never emptied below 0 (so ~65% of events are adds). Q: how many blocks are in the box at the end?
"""
from PIL import Image, ImageDraw

from stc.gen.common import H, PLAIN, W, jitter_color, schedule

BLOCK = (50, 110, 200)
BOX = (140, 95, 55)


def make(rng, fps, duration, n_events, dur_rng, look=PLAIN):
    block = jitter_color(rng, BLOCK, 3 * look["jitter"])        # block color varies a lot; box stays brown-ish
    box = jitter_color(rng, BOX, look["jitter"])
    windows = schedule(rng, n_events, 0.8, duration - 0.5, dur_rng, 0.25)
    count, events = 0, []
    for ts, te in windows:
        op = "add" if (count == 0 or rng.random() < 0.65) else "remove"
        before, count = count, count + (1 if op == "add" else -1)
        events.append({"t_start": ts, "t_end": te, "event": op, "entity": "box", "before": before, "after": count})
    s, dx = look["s"], look["dx"]
    cx, by0, half = 224 + dx, 140, 60 * s                           # box centre x, top y, half width
    b = 16 * s                                                      # block half size

    def render(t):
        img = Image.new("RGB", (W, H), look["bg"])
        d = ImageDraw.Draw(img)
        d.rectangle([0, 230, W, H], fill=look["table"])
        for e in events:
            if e["t_start"] <= t < e["t_end"]:
                p = (t - e["t_start"]) / (e["t_end"] - e["t_start"])
                if e["event"] == "add":                              # enters from top-left
                    x, y = 40 + dx + (cx - 40 - dx) * p, 10 + (by0 + 20 - 10) * p
                else:                                                # exits to top-right
                    x, y = cx + (408 + dx - cx) * p, (by0 + 20) - (by0 + 10) * p
                d.rectangle([x - b, y - b, x + b, y + b], fill=block, outline=(20, 40, 90))
        d.rectangle([cx - half, by0, cx + half, 230], fill=box, outline=(70, 45, 25), width=3)
        return img

    transcript = ["The box starts empty."]
    transcript += [f"{e['t_start']}-{e['t_end']}s: a block is " +
                   ("put into the box." if e["event"] == "add" else "taken out of the box.") for e in events]
    q = ("Blocks are put into or taken out of an opaque box, which starts empty. "
         "How many blocks are in the box at the end of the video? Answer with a single integer.")
    return render, events, q, str(count), "number", None, " ".join(transcript), {"initial": 0}
