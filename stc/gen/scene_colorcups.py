"""Colored cups (proposal §6.2, D15: no shuffles). Replaces the identical-cup shell game.

Three cups of distinct colors stand at fixed positions (color-to-position is random per clip). A yellow ball is
shown under one cup at the start. Each event moves the ball: the cup holding it and a target cup lift, the ball
travels to the target, both cups lower. The ball is visible only while cups are lifted or it is in transit.
Event: move(<from>-><to>); state = color of the cup holding the ball.
Q: which color cup holds the ball at the end?
"""
import math

from PIL import Image, ImageDraw

from stc.gen.common import H, PLAIN, W, jitter_color, schedule

COLORS = {"red": (200, 50, 50), "green": (50, 150, 70), "blue": (50, 90, 200)}
NAMES = list(COLORS)
BALL = (250, 205, 20)
SLOT_X = [112, 224, 336]
TABLE_Y = 190
REVEAL_END = 1.5
LIFT = 45


def _lift(p):
    """Cup height during an event: up over the first 20%, held, down over the last 20%."""
    return LIFT * min(1.0, p / 0.2, (1 - p) / 0.2)


def make(rng, fps, duration, n_events, dur_rng, look=PLAIN):
    order = [NAMES[i] for i in rng.permutation(3)]               # order[slot] = color at that slot
    x_of = {c: SLOT_X[s] + look["dx"] for s, c in enumerate(order)}
    fill = {c: jitter_color(rng, COLORS[c], look["jitter"]) for c in NAMES}
    s = look["s"]
    ball = NAMES[int(rng.integers(3))]
    init = ball
    events = []
    for ts, te in schedule(rng, n_events, REVEAL_END + 0.3, duration - 0.5, dur_rng, 0.25):
        dst = [c for c in NAMES if c != ball][int(rng.integers(2))]
        events.append({"t_start": ts, "t_end": te, "event": f"move({ball}->{dst})", "entity": "ball",
                       "before": ball, "after": dst})
        ball = dst

    def render(t):
        lifts = {c: 0.0 for c in NAMES}
        holder, ball_xy, in_transit = init, None, False
        if t < REVEAL_END:
            lifts[init] = LIFT
        for e in events:
            src, dst = e["before"], e["after"]
            if t >= e["t_end"]:
                holder = dst
            elif t >= e["t_start"]:
                p = (t - e["t_start"]) / (e["t_end"] - e["t_start"])
                lifts[src] = lifts[dst] = _lift(p)
                q = min(max((p - 0.25) / 0.5, 0.0), 1.0)          # ball travels during the middle half
                x = x_of[src] + (x_of[dst] - x_of[src]) * q
                ball_xy = (x, TABLE_Y - 12 * s - 40 * math.sin(math.pi * q))
                in_transit = 0 < q < 1
                break
        if ball_xy is None:
            ball_xy = (x_of[holder], TABLE_Y - 12 * s)

        img = Image.new("RGB", (W, H), look["bg"])
        d = ImageDraw.Draw(img)
        d.rectangle([0, TABLE_Y, W, H], fill=look["table"])

        def draw_ball():
            bx, by, r = ball_xy[0], ball_xy[1], 12 * s
            d.ellipse([bx - r, by - r, bx + r, by + r], fill=BALL, outline=(150, 120, 0))

        if not in_transit:                                         # resting ball: cups drawn over it
            draw_ball()
        for c in NAMES:
            x, y = x_of[c], TABLE_Y - lifts[c]
            d.polygon([(x - 34 * s, y), (x + 34 * s, y), (x + 24 * s, y - 70 * s), (x - 24 * s, y - 70 * s)],
                      fill=fill[c], outline=(40, 40, 40))
        if in_transit:                                             # moving ball passes in front of cups
            draw_ball()
        return img

    transcript = [f"0.0-{REVEAL_END}s: the ball is shown under the {init} cup."]
    transcript += [f"{e['t_start']}-{e['t_end']}s: the ball is moved from the {e['before']} cup to the "
                   f"{e['after']} cup." for e in events]
    q = ("Three cups of different colors (red, green, blue) stand on a table. At the start, a yellow ball is "
         "shown under one cup. The ball is then moved from cup to cup several times. Which cup holds the ball "
         "at the end of the video? Answer with one word: red, green, or blue.")
    extra = {"cup_order": order, "initial": init}
    return render, events, q, ball, "choice", NAMES, " ".join(transcript), extra
