"""Merge the parts of a study run (one protocol) and summarise them.

Each take's value is averaged over seeds, then over the 15 takes. Comparisons are take
by take with a two-sided Wilcoxon test on the per-take seed means:
- families: GNN against MLP, Transformer_matched, Transformer and B2;
- design study: every graph-network variant against the reference ``GNN``.
Prediction: soloist NLL of strikes, offsets and intensities. Generation: distance to
the real soloist for each measure of ``djembe.solo.compare`` ("closer" = smaller
distance, or smaller gap to the real soloist's own value).

    python experiments/study/summarise.py <run dir>/part_*.json --out results/study_take.json --expect-seeds 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

PRED = ("nll_hit", "nll_delta", "nll_intensity")
GEN_DIST = ("profile_l1", "timing_w1_ms", "intensity_w1")
GEN_TO_REAL = ("timing_lag1", "distinct_rate", "density_ratio", "timing_lag12", "timing_drift", "profile_stability",
               "accent_stability", "self_return")


def _test(d: pd.Series) -> dict:
    """Takes where the first model is better (negative difference), and a two-sided Wilcoxon test."""
    d = d.dropna()
    return {"first_better_on": int((d < 0).sum()), "takes": int(d.size),
            "wilcoxon_p": float(wilcoxon(d).pvalue) if (d != 0).any() and d.size > 1 else 1.0}


FAMILY_RIVALS = ("MLP", "Transformer_matched", "Transformer", "B2_markov")


def summarise(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    out = {"protocol": sorted(df["protocol"].unique()), "n_takes": int(df["take"].nunique()),
           "seeds": sorted(int(s) for s in df["seed"].unique())}
    pred = df[df["kind"] == "prediction"].groupby(["take", "model"])[list(PRED)].mean()
    models = list(pred.index.get_level_values(1).unique())
    out["params"] = {m: int(v) for m, v in df[df["kind"] == "prediction"].groupby("model")["params"].first()
                     .dropna().items()} if "params" in df else {}
    out["prediction_mean"] = pred.groupby("model").mean().round(4).to_dict(orient="index")
    vs = lambda a, b: {m: _test(pred.xs(a, level=1)[m] - pred.xs(b, level=1)[m]) for m in PRED}
    out["families"] = {f"GNN vs {b}": vs("GNN", b) for b in FAMILY_RIVALS if b in models}
    out["design"] = {f"{a} vs GNN": vs(a, "GNN") for a in models if a.startswith("GNN_")}

    measures = [m for m in GEN_DIST + GEN_TO_REAL if m in df.columns]
    gen = df[df["kind"] == "generation"].groupby(["take", "model"])[measures].mean()
    out["generation_mean"] = gen.groupby("model").mean().round(4).to_dict(orient="index")
    real = gen.xs("real_heldout", level=1)
    to_real = [m for m in GEN_TO_REAL if m in measures]
    dist = {m: pd.concat([gen.xs(m, level=1)[list(GEN_DIST)], (gen.xs(m, level=1)[to_real] - real[to_real]).abs()],
                         axis=1)
            for m in gen.index.get_level_values(1).unique() if m != "real_heldout"}
    gvs = lambda a, b: {m: _test(dist[a][m] - dist[b][m]) for m in dist[a].columns}
    rivals = [b if b != "B2_markov" else "Markov_B2" for b in FAMILY_RIVALS]
    out["generation_families"] = {f"GNN vs {b}": gvs("GNN", b) for b in rivals if b in dist}
    out["generation_design"] = {f"{a} vs GNN": gvs(a, "GNN") for a in dist if a.startswith("GNN_")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-seeds", type=int, default=None)
    args = ap.parse_args()
    rows = [r for p in args.parts for r in json.loads(Path(p).read_text())["rows"]]
    seen = {(r["take"], r["model"], r["seed"], r["kind"]) for r in rows}
    if len(seen) != len(rows):
        raise SystemExit(f"duplicate rows: {len(rows) - len(seen)}")
    if args.expect_seeds is not None:
        for t in {r["take"] for r in rows}:
            n = len({r["seed"] for r in rows if r["take"] == t})
            if n != args.expect_seeds:
                raise SystemExit(f"{t}: {n} seeds, expected {args.expect_seeds}")
    summary = summarise(rows)
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    pm = pd.DataFrame(summary["prediction_mean"]).T
    print(pm.to_string())
    print("->", args.out)


if __name__ == "__main__":
    main()
