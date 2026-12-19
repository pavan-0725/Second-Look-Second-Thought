"""Contact sheet for checking a scene by eye: one row per clip = frame 0, then every frame around its first event.

  python -m stc.gen.contact_sheet --index data/gen_check_colorcups/index.jsonl --n 10 --out sheet.png
"""
import argparse
import json
import os

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.4)
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(args.index))
    metas = [json.loads(l) for l in open(args.index)][: args.n]
    rows = []
    for m in metas:
        e, fps = m["events"][0], m["fps"]
        idx = [0] + list(range(max(0, int((e["t_start"] - 0.2) * fps)), min(m["n_frames"], int((e["t_end"] + 0.2) * fps) + 2)))
        rows.append((f"{m['clip_id']}  {e['event']}  ({e['t_start']}-{e['t_end']}s)  answer={m['answer']}",
                     [Image.open(os.path.join(root, m["frames_dir"], f"{i:06d}.jpg")) for i in idx]))
    w, h = int(448 * args.scale), int(256 * args.scale)
    cols = max(len(ims) for _, ims in rows)
    sheet = Image.new("RGB", (w * cols, (h + 16) * len(rows)), "white")
    d = ImageDraw.Draw(sheet)
    for r, (label, ims) in enumerate(rows):
        y = r * (h + 16)
        d.text((4, y + 2), label, fill="black")
        for c, im in enumerate(ims):
            sheet.paste(im.resize((w, h)), (c * w, y + 16))
    sheet.save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
