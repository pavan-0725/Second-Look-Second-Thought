"""Poster figures (step 3.1) from analyze_test.py's JSON. Static PNG + PDF, light background (print).

  fig_tradeoff   accuracy vs cost per scene (small multiples): every method on the same test clips, 95% CI bars;
                 color + marker = family (frame baselines / repair policies / upper bounds), every point labelled
  fig_attrib     the 2x2 attribution at the 16-frame overview: % of each wrong bucket that each method gets right

  python -m stc.experiments.plots results/test_summary_v1_dx.json --out figures/
Palette: validated categorical slots 1-2 (blue, orange; all-pairs CVD/normal-vision pass) + neutral gray for
upper bounds; below-3:1 contrast is relieved by direct labels on every mark (dataviz skill, palette.md).
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FAM = {"baselines": ("#257de0", "o", "frame baselines (log + replay)"),
       "ours": ("#f47230", "D", "repair policies (ours)"),
       "bound": ("#8c8c8c", "^", "upper bounds (gold frames / oracle)")}


def family_and_label(name):
    """(family, short label) or None to skip. 'overview only' = u16 (same frames, prompt, decoding)."""
    if name == "overview only (stop)" or name.startswith(("untrained", "fine-tuned")):
        return None                                  # untrained: direct answers, cost not comparable
    if name.endswith("log+replay"):
        c = name.split()[0]
        return ("bound", "o24 (gold frames)") if c == "o24" else ("baselines", c)
    if name.startswith("oracle"):
        return "bound", "oracle: best action" if "depth-1" in name else "oracle: search → best"
    if name.startswith("controller") and "chosen" not in name:
        return None                                  # extra lambdas: in the table, not in the figures
    lab = (name.replace("always search_cp", "search").replace("search_cp", "search").replace(" -> ", " → ")
           .replace("verify_all", "verify"))
    if lab.startswith("controller"):
        lab = "controller" + (" → verify" if lab.endswith("→ verify") else "")
    return "ours", lab


def place_labels(ax, pts):
    """pts: [(x, y, text)]. Tries offsets right / left / above / below of each point and keeps the first whose
    box overlaps no placed label and stays inside the axes."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inside = ax.get_window_extent(r)
    from matplotlib.transforms import Bbox
    placed = [Bbox.from_extents(px - 7, py - 7, px + 7, py + 7)             # the markers themselves
              for px, py in (ax.transData.transform((x, y)) for x, y, _ in pts)]
    for x, y, t in sorted(pts, key=lambda p: -p[1]):
        for dx, dy, ha, va in ((7, 0, "left", "center"), (-7, 0, "right", "center"), (0, 9, "center", "bottom"),
                               (0, -9, "center", "top"), (7, 10, "left", "bottom"), (7, -10, "left", "top"),
                               (-7, 10, "right", "bottom"), (-7, -10, "right", "top")):
            a = ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=8,
                            color=INK)
            bb = a.get_window_extent(r).expanded(1.04, 1.1)
            ok = (bb.x0 >= inside.x0 and bb.x1 <= inside.x1 and bb.y0 >= inside.y0 and bb.y1 <= inside.y1
                  and not any(bb.overlaps(o) for o in placed))
            if ok:
                placed.append(bb)
                break
            a.remove()
        else:                                        # nothing free: keep the first choice
            ax.annotate(t, (x, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8, color=INK)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_tradeoff(S, scenes, path):
    fig, axes = plt.subplots(1, len(scenes), figsize=(6.2 * len(scenes), 4.8), sharey=True)
    axes = [axes] if len(scenes) == 1 else axes
    all_pts = []
    for ax, scene in zip(axes, scenes):
        style(ax)
        pts, xmax = [], 0.0
        all_pts.append(pts)
        for name, s in S[scene]["methods"].items():
            fl = family_and_label(name)
            if fl is None:
                continue
            fam, lab = fl
            pts.append((s["cost"], s["acc"], lab))
            xmax = max(xmax, s["cost"])
            color, marker, _ = FAM[fam]
            ax.errorbar(s["cost"], s["acc"], yerr=[[s["acc"] - s["lo"]], [s["hi"] - s["acc"]]], fmt="none",
                        ecolor=color, elinewidth=1.2, alpha=0.6, capsize=0)
            ax.plot(s["cost"], s["acc"], marker=marker, markersize=8, color=color, linestyle="none",
                    markerfacecolor="white" if fam == "bound" else color, markeredgewidth=2 if fam == "bound" else 0,
                    markeredgecolor=color)
        ax.set_title({"box": "Box (count)", "colorcups": "Colored cups (location)", "both": "Both scenes"}[scene],
                     color=INK, fontsize=11, loc="left")
        ax.set_xlabel("cost (model latency, 16-frame overview = 1)", color=INK2, fontsize=9)
        ax.set_ylim(0, 105)
        ax.set_xlim(0.8, xmax + 0.9)
    axes[0].set_ylabel("final-state accuracy, % (95% CI)", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ax, P in zip(axes, all_pts):
        place_labels(ax, P)
    handles = [plt.Line2D([], [], marker=m, color=c, linestyle="none", markersize=8,
                          markerfacecolor="white" if f == "bound" else c, markeredgewidth=2 if f == "bound" else 0,
                          markeredgecolor=c, label=l) for f, (c, m, l) in FAM.items()]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, path)


def fig_attrib(S, scenes, path):
    """Rows = scenes; columns = the overview's uncovered buckets: 'wrong' (share fixed) and 'correct' (share kept
    right; 100 - harm). Covered & wrong is ~empty (step 2.2: every u16 error is a missed event), so it is left out."""
    cols = (("uncovered & wrong", "fixed: % of overview-wrong clips now right"),
            ("uncovered & correct", "kept: % of overview-right clips still right"))
    fig, axes = plt.subplots(len(scenes), 2, figsize=(11, 2.6 * len(scenes) + 0.6), squeeze=False, sharex=True)
    for i, scene in enumerate(scenes):
        B = S[scene]["buckets"]
        for j, (b, title) in enumerate(cols):
            ax = axes[i][j]
            style(ax)
            ax.grid(False, axis="y")
            ms = [m for m in B[b] if m != "n" and family_and_label(m) and B[b][m] is not None]
            for k, m in enumerate(ms):
                fam, lab = family_and_label(m)
                c = FAM[fam][0]
                ax.barh(k, B[b][m], height=0.7, color="white" if fam == "bound" else c, edgecolor=c,
                        linewidth=1.5 if fam == "bound" else 0)
                ax.annotate(f"{B[b][m]:.0f}", (B[b][m], k), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK)
            ax.set_yticks(range(len(ms)))
            ax.set_yticklabels([family_and_label(m)[1] for m in ms], color=INK, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(0, 110)
            ax.set_xticks(range(0, 101, 25))
            name = {"box": "Box", "colorcups": "Colored cups"}[scene]
            ax.set_title(f"{name} — {title} (n={B[b]['n']})", color=INK, fontsize=9, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="white" if f == "bound" else c, edgecolor=c, linewidth=1.5,
                             label=l) for f, (c, _, l) in FAM.items()]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (2.6 * len(scenes) + 0.6)))
    save(fig, path)


def save(fig, path):
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    print(f"wrote {path}.png / .pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary", help="analyze_test.py --json output")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    S = json.load(open(a.summary))
    scenes = [s for s in ("box", "colorcups") if s in S]
    os.makedirs(a.out, exist_ok=True)
    fig_tradeoff(S, scenes, os.path.join(a.out, "fig_tradeoff"))
    fig_attrib(S, scenes, os.path.join(a.out, "fig_attrib"))


if __name__ == "__main__":
    main()
