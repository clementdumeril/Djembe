"""Figures of the study, from the merged result files.

- ``study_families.png``: soloist NLL per held-out take (seed mean) for each model family,
  seen rhythm (leave-one-take-out) and unseen rhythm (leave-one-piece-out);
- ``study_design.png``: each graph-network variant minus the reference GNN, per take
  (positive = worse), both protocols;
- ``study_generation.png``: how the generated soloists repeat and vary figures and how
  their timing hangs together, against the real soloist;
- ``study_echo.png``: the networks against the echo tables of ``tables.py`` (mean NLL,
  both protocols);
- ``study_repetition.png``: how close each cycle is to a recent figure, and whether the
  soloist copies whole figures or pulse by pulse (``repetition.py``).

    python experiments/study/plot.py --take results/study_take.json --piece results/study_piece.json --out docs/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
COLOR = {"GNN": "#2a78d6", "MLP": "#eb6834", "Transformer_matched": "#1baf7a", "Transformer": "#6250d6",
         "B2_markov": "#8a8984", "B1_position": "#b8b7b0", "Markov_B2": "#8a8984", "real_heldout": INK}
LABEL = {"GNN": "GNN\n56 k", "MLP": "MLP\n59 k", "Transformer_matched": "Transf.\n60 k",
         "Transformer": "Transf.\n181 k", "B2_markov": "Markov\n(B2)", "B1_position": "Per pos.\n(B1)",
         "Markov_B2": "Markov\n(B2)", "real_heldout": "Real\nsoloist"}
PRED = {"nll_hit": "Strikes", "nll_delta": "Offsets", "nll_intensity": "Intensities"}
PROTOCOLS = {"take": "Rhythm seen in training", "piece": "Rhythm never heard"}
DESIGN = [("Aggregation", [("GNN_sum", "sum"), ("GNN_max", "max"), ("GNN_attn", "attention")]),
          ("Weights", [("GNN_shared", "one matrix for all edges")]),
          ("Edges removed", [("GNN_no_next_pulse", "no next pulse"), ("GNN_no_same_pulse", "no same pulse"),
                             ("GNN_no_prev_cycle", "no previous cycle")]),
          ("Depth", [("GNN_L1", "1 layer"), ("GNN_L2", "2 layers"), ("GNN_L4", "4 layers"), ("GNN_L6", "6 layers")]),
          ("Width", [("GNN_d32", "width 32"), ("GNN_d128", "width 128")])]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def per_take(path: str, kind: str) -> pd.DataFrame:
    rows = json.loads(Path(path).read_text())["rows"]
    df = pd.DataFrame([r for r in rows if r["kind"] == kind])
    cols = [c for c in df.columns if c.startswith("nll_") or c in GEN]
    return df.groupby(["take", "model"])[cols].mean()


GEN = ["self_return", "distinct_rate", "timing_lag1"]


def families(files: dict, out: Path) -> None:
    models = ["GNN", "Transformer_matched", "Transformer", "MLP", "B2_markov", "B1_position"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), constrained_layout=True)
    rng = np.random.default_rng(0)
    for r, (proto, title) in enumerate(PROTOCOLS.items()):
        d = per_take(files[proto], "prediction")
        for c, (col, name) in enumerate(PRED.items()):
            ax = axes[r, c]
            style(ax)
            for j, m in enumerate(models):
                v = d.xs(m, level=1)[col].to_numpy()
                ax.scatter(j + rng.uniform(-0.16, 0.16, v.size), v, s=14, color=COLOR[m], alpha=0.55, lw=0)
                ax.plot([j - 0.3, j + 0.3], [v.mean()] * 2, color=COLOR[m], lw=2.2, solid_capstyle="round")
            ax.set_xticks(range(len(models)), [LABEL[m] for m in models], fontsize=7.5)
            ax.set_title(f"{name}", fontsize=10, color=INK, loc="left")
            if c == 0:
                ax.set_ylabel(f"{title}\nNLL (nats, lower is better)", fontsize=9, color=INK)
    fig.suptitle("Soloist prediction on held-out takes: one dot per take (mean of 3 seeds), bar = mean of 15 takes",
                 fontsize=10.5, color=INK)
    fig.savefig(out / "study_families.png", dpi=170)
    plt.close(fig)


def design(files: dict, out: Path) -> None:
    labels = [(g, m, lab) for g, items in DESIGN for m, lab in items]
    y = np.arange(len(labels))[::-1]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 8.4), constrained_layout=True, sharey=True)
    rng = np.random.default_rng(0)
    for r, (proto, title) in enumerate(PROTOCOLS.items()):
        d = per_take(files[proto], "prediction")
        ref = d.xs("GNN", level=1)
        for c, (col, name) in enumerate(PRED.items()):
            ax = axes[r, c]
            style(ax)
            ax.yaxis.grid(False)
            ax.xaxis.grid(True, color=GRID, lw=0.6)
            ax.axvline(0, color=MUTED, lw=1)
            for yy, (_, m, _) in zip(y, labels):
                diff = (d.xs(m, level=1)[col] - ref[col]).to_numpy()
                ax.scatter(diff, yy + rng.uniform(-0.18, 0.18, diff.size), s=10, color="#2a78d6", alpha=0.35, lw=0)
                ax.plot(np.median(diff), yy, "D", ms=5.5, color=INK)
            lim = np.nanpercentile(np.abs(ax.get_xlim()), 100)
            ax.set_xlim(-max(lim, 0.05), max(lim, 0.05))
            ax.set_title(f"{name}  ({title.lower()})", fontsize=9.5, color=INK, loc="left")
            ax.set_xlabel("variant minus GNN (nats); > 0 = worse", fontsize=8, color=MUTED)
            if c == 0:
                ax.set_yticks(y, [f"{lab}" for _, _, lab in labels], fontsize=8)
                for g, items in DESIGN:
                    first = [yy for yy, (gg, _, _) in zip(y, labels) if gg == g][0]
                    ax.text(-0.02, first + 0.42, g.upper(), transform=ax.get_yaxis_transform(), ha="right",
                            fontsize=6.5, color=MUTED, fontweight="bold")
    fig.suptitle("Design of the graph network, one change at a time from the reference "
                 "(mean aggregation, one matrix per edge type, 3 layers, width 64)\n"
                 "dots: held-out takes (mean of 3 seeds); diamond: median", fontsize=10, color=INK)
    fig.savefig(out / "study_design.png", dpi=170)
    plt.close(fig)


def generation(files: dict, out: Path) -> None:
    models = ["real_heldout", "GNN", "Transformer_matched", "Transformer", "MLP", "Markov_B2"]
    names = {"self_return": "Cycles returning to a figure\nplayed earlier",
             "distinct_rate": "Distinct figures\n(share of cycles)",
             "timing_lag1": "Timing: correlation of\nsuccessive offsets"}
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), constrained_layout=True)
    for r, (proto, title) in enumerate(PROTOCOLS.items()):
        d = per_take(files[proto], "generation")
        for c, (col, name) in enumerate(names.items()):
            ax = axes[r, c]
            style(ax)
            vals = [d.xs(m, level=1)[col].mean() for m in models]
            ax.bar(range(len(models)), vals, width=0.62, color=[COLOR[m] for m in models])
            ax.axhline(vals[0], color=INK, lw=0.8, ls=(0, (3, 3)))
            for j, v in enumerate(vals):
                ax.text(j, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
            ax.set_xticks(range(len(models)), [LABEL[m] for m in models], fontsize=7.5)
            ax.set_ylim(0, 1)
            ax.set_title(name, fontsize=9.5, color=INK, loc="left")
            if c == 0:
                ax.set_ylabel(title, fontsize=9, color=INK)
    fig.suptitle("Generated soloists against the real one (dashed line), mean of 15 held-out takes, temperature 1",
                 fontsize=10.5, color=INK)
    fig.savefig(out / "study_generation.png", dpi=170)
    plt.close(fig)


ECHO_ROWS = [("GNN", "GNN (56 k)"), ("Transformer_matched", "Transformer (60 k)"), ("Transformer", "Transformer (181 k)"),
             ("MLP", "MLP (59 k)"), ("table_echo", "Echo table: same pulse, 3 cycles\n+ previous pulse"),
             ("table_echo_cycle", "Echo table: same pulse, 3 cycles"), ("table_prev_pulse", "Table: previous pulse"),
             ("table_position", "Table: pulse only (B1)")]
TABLE_INK = "#8a8984"


def echo(files: dict, tables: str, out: Path) -> None:
    tab = json.loads(Path(tables).read_text())["summary"]["mean"]
    means = {}
    for proto in PROTOCOLS:
        net = json.loads(Path(files[proto]).read_text())["summary"]["prediction_mean"]
        means[proto] = {**net, **tab[proto]}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), layout="constrained", sharey=True)
    y = np.arange(len(ECHO_ROWS))[::-1]
    for c, (col, name) in enumerate(PRED.items()):
        ax = axes[c]
        style(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        for yy, (m, _) in zip(y, ECHO_ROWS):
            a, b = means["take"][m][col], means["piece"][m][col]
            color = COLOR.get(m, TABLE_INK)
            ax.plot([a, b], [yy, yy], color=color, lw=1.4, alpha=0.6)
            ax.plot(a, yy, "o", ms=7, color=color, mec="white", mew=1.2)
            ax.plot(b, yy, "o", ms=7, mfc="white", mec=color, mew=1.8)
        ax.axhspan(-0.5, 3.5, color="#f3f2ee", zorder=0)
        ax.set_title(name, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("NLL (nats), lower is better", fontsize=8, color=MUTED)
        if c == 0:
            ax.set_yticks(y, [lab for _, lab in ECHO_ROWS], fontsize=8)
    axes[0].plot([], [], "o", color=MUTED, label="rhythm seen in training")
    axes[0].plot([], [], "o", mfc="white", mec=MUTED, mew=1.8, label="rhythm never heard")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=8.5, frameon=False)
    fig.suptitle("Networks against tables without learning (shaded: tables of counts). Mean of 15 held-out takes",
                 fontsize=10.5, color=INK)
    fig.savefig(out / "study_echo.png", dpi=170)
    plt.close(fig)


REP_MODELS = [("real", "real", "Real soloist"), ("take", "GNN", "GNN"), ("take", "Transformer_matched", "Transformer 60 k"),
              ("take", "MLP", "MLP")]


def repetition(path: str, out: Path) -> None:
    s = json.loads(Path(path).read_text())["summary"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1]})
    for ax in (a, b):
        style(ax)
    n = np.arange(7)
    for proto, m, lab in REP_MODELS:
        v = [s[f"{proto}/{m}"][f"nearest_{i}"] for i in n]
        color = COLOR["real_heldout"] if m == "real" else COLOR[m]
        a.plot(n, v, "-o", color=color, lw=2, ms=6, mec="white", mew=1, label=lab)
    a.set_xticks(n, ["0\nexact", "1", "2", "3", "4", "5", "6+"], fontsize=8)
    a.set_xlabel("pulses that differ from the closest of the 3 previous cycles", fontsize=8.5, color=MUTED)
    a.set_ylabel("share of cycles", fontsize=9, color=INK)
    a.set_title("How far each cycle is from a recent figure", fontsize=10, color=INK, loc="left")
    a.legend(fontsize=8, frameon=False)
    y = np.arange(len(REP_MODELS))[::-1]
    for yy, (proto, m, lab) in zip(y, REP_MODELS):
        r = s[f"{proto}/{m}"]
        color = COLOR["real_heldout"] if m == "real" else COLOR[m]
        b.plot([r["copy_if_changed"], r["copy_if_copied"]], [yy, yy], color=color, lw=1.6, alpha=0.6)
        b.plot(r["copy_if_changed"], yy, "o", ms=7, mfc="white", mec=color, mew=1.8)
        b.plot(r["copy_if_copied"], yy, "o", ms=7, color=color, mec="white", mew=1.2)
    b.yaxis.grid(False)
    b.xaxis.grid(True, color=GRID, lw=0.6)
    b.set_yticks(y, [lab for _, _, lab in REP_MODELS], fontsize=8.5)
    b.set_xlim(0.55, 0.95)
    b.set_xlabel("probability of copying pulse k from the previous cycle", fontsize=8.5, color=MUTED)
    b.set_title("Whole figures or pulse by pulse?", fontsize=10, color=INK, loc="left")
    b.plot([], [], "o", color=MUTED, label="if every earlier pulse of the cycle was copied")
    b.plot([], [], "o", mfc="white", mec=MUTED, mew=1.8, label="if one was already changed")
    fig.legend(*b.get_legend_handles_labels(), loc="outside lower right", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Repetition of figures: real soloists against generated ones (rhythm seen in training, "
                 "15 takes x 3 seeds)", fontsize=10.5, color=INK)
    fig.savefig(out / "study_repetition.png", dpi=170)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--take", default="results/study_take.json")
    ap.add_argument("--piece", default="results/study_piece.json")
    ap.add_argument("--tables", default="results/study_tables.json")
    ap.add_argument("--repetition", default="results/study_repetition.json")
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {"take": args.take, "piece": args.piece}
    families(files, out)
    design(files, out)
    generation(files, out)
    echo(files, args.tables, out)
    repetition(args.repetition, out)
    print("->", out)


if __name__ == "__main__":
    main()
