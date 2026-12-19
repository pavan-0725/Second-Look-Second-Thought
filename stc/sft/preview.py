"""Look at SFT examples before training (proposal §11 step 1.5: inspect ~20 by eye).
One PNG per example: the frames with their timestamps, then the target text; also prints the instruction.

  python -m stc.sft.preview --file $DATA_ROOT/sft/train.jsonl --n 20 --out-dir results/sft_preview
"""
import argparse
import json
import os
import sys
import textwrap

from PIL import Image, ImageDraw

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stage0"))
import paths as cfg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    exs = [json.loads(l) for l in open(a.file)][: a.n]
    w, h, cols = 179, 102, 8
    for e in exs:
        stamps = [c["text"] for c in e["content"] if c["type"] == "text" and c["text"].startswith("t=")]
        rows = (len(e["images"]) + cols - 1) // cols
        lines = textwrap.wrap(e["target"].replace("\n", "  |  "), 150)
        img = Image.new("RGB", (w * cols, rows * (h + 14) + 16 * len(lines) + 24), "white")
        d = ImageDraw.Draw(img)
        d.text((4, 2), f"{e['id']}  {e['task']}  type={e['type']}  clip={e['clip_id']}", fill="black")
        for k, (p, t) in enumerate(zip(e["images"], stamps)):
            x, y = (k % cols) * w, 16 + (k // cols) * (h + 14)
            img.paste(Image.open(os.path.join(cfg.DATA, p)).resize((w, h)), (x, y + 12))
            d.text((x + 2, y), t, fill="black")
        for j, line in enumerate(lines):
            d.text((4, 20 + rows * (h + 14) + 16 * j), line, fill=(150, 0, 0))
        img.save(os.path.join(a.out_dir, f"{e['id']}.png"))
        print(f"{e['id']} [{e['task']}/{e['type']}] {e['content'][-1]['text'][-90:]!r}\n    -> {e['target']!r}")
    print(f"wrote {len(exs)} images to {a.out_dir}")


if __name__ == "__main__":
    main()
