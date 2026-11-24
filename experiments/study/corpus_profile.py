"""What the soloist does in each piece, in summary: where it strikes and how it places its strokes.

Per piece and pulse, averaged over the takes of the piece: the share of cycles in which
the soloist strikes, and the median offset of its strokes in milliseconds (offsets
relative to the take's median, as in the grid), with the accompanying jembe's for
reference. Only summary statistics are drawn; the corpus itself is not redistributed.

    python experiments/study/corpus_profile.py --out docs/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from djembe import dataset as d  # noqa: E402
from djembe import grid as gr  # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
SOLO_C, J2_C = "#2a78d6", "#8a8984"


def profile(grids: list[gr.TakeGrid], inst: int) -> tuple[np.ndarray, np.ndarray]:
    rate, off = [], []
    for g in grids:
        x = g.x[:, :, inst]
        hit = x[..., 0] > 0
        ms = x[..., 2] * (np.exp(g.log_T)[:, None] / 12) * 1000
        ok = hit & (np.abs(x[..., 2]) <= 0.5)
        rate.append(hit.mean(0))
        off.append([np.median(ms[ok[:, k], k]) if ok[:, k].sum() >= 10 else np.nan for k in range(12)])
    return np.mean(rate, 0), np.nanmean(off, 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()
    events = d.load_events()
    grids = [gr.take_grid(events, t) for t in d.TAKES]
    pieces = sorted({g.piece for g in grids})
    fig, axes = plt.subplots(2, len(pieces), figsize=(11, 5.2), layout="constrained", sharey="row")
    k = np.arange(12)
    for c, piece in enumerate(pieces):
        mine = [g for g in grids if g.piece == piece]
        rate, off = profile(mine, 0)
        _, off2 = profile(mine, 1)
        a, b = axes[0, c], axes[1, c]
        for ax in (a, b):
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(GRID)
            ax.tick_params(colors=MUTED, labelsize=8)
            ax.yaxis.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for beat in (2.5, 5.5, 8.5):
                ax.axvline(beat, color=GRID, lw=0.8, ls=(0, (2, 2)))
        a.bar(k, rate, width=0.7, color=SOLO_C)
        a.set_ylim(0, 1)
        a.set_title(f"{piece} ({len(mine)} takes)", fontsize=10, color=INK, loc="left")
        b.axhline(0, color=MUTED, lw=0.8)
        b.plot(k, off2, "o", color=J2_C, ms=5, label="accompanying jembe")
        b.plot(k, off, "-o", color=SOLO_C, ms=5, lw=2, label="soloist")
        for ax in (a, b):
            ax.set_xticks(k, [str(i + 1) for i in k], fontsize=8)
        b.set_xlabel("pulse (dashed lines: the 4 beats of 3 pulses)", fontsize=8, color=MUTED)
        if c == 0:
            a.set_ylabel("share of cycles\nwith a soloist stroke", fontsize=9, color=INK)
            b.set_ylabel("median offset (ms)\n< 0 early, > 0 late", fontsize=9, color=INK)
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=8.5, frameon=False)
    fig.suptitle("Where the soloist strikes and how it places its strokes, per piece (summary over takes)",
                 fontsize=10.5, color=INK)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "study_corpus.png", dpi=170)
    print("->", out / "study_corpus.png")


if __name__ == "__main__":
    main()
