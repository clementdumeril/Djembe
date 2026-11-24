"""Echo tables: how far does "the soloist repeats itself" go, without any learning?

Reference models made of counts and one linear regression, scored exactly like the
networks (soloist, target cycles from the fourth on, same held-out takes):

- strikes, a table of strike rates indexed by
  - ``echo_cycle``: the pulse and what the soloist played at that pulse in each of the
    last 3 cycles (12 x 8 cells);
  - ``echo``: the same plus whether the soloist struck at the previous pulse (12 x 16);
  - ``position``: the pulse only (B1) and ``prev_pulse``: pulse and previous pulse;
- offsets and intensities, a Gaussian per pulse whose mean is the per-pulse mean plus
  a linear function (fitted on the training takes) of
  - ``echo_cycle``: the soloist's mean residual at the same pulse in the last 3 cycles;
  - ``prev_pulse``: the residual of its previous stroke (within 12 pulses);
  - ``echo``: both.

Seen rhythm: fitted on the other takes of the same piece. Never-heard rhythm: fitted on
the takes of the two other pieces, pooled. Offsets beyond half a pulse are not scored,
as everywhere else.

    python experiments/study/tables.py --out results/study_tables.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from djembe import dataset as d
from djembe import grid as gr
from djembe.solo import SOLO

K = 4
LOG2PI = np.log(2 * np.pi)
STRIKE_KEYS = {
    "position": lambda h, c, k, prev: (k,),
    "prev_pulse": lambda h, c, k, prev: (k, prev),
    "echo_cycle": lambda h, c, k, prev: (k, h[c - 1, k], h[c - 2, k], h[c - 3, k]),
    "echo": lambda h, c, k, prev: (k, h[c - 1, k], h[c - 2, k], h[c - 3, k], prev),
}
GAUSS_FEATURES = {"position": [], "prev_pulse": [1], "echo_cycle": [2], "echo": [1, 2]}


def strike_items(h: np.ndarray, key) -> list[tuple]:
    out = []
    for c in range(K - 1, len(h)):
        for k in range(12):
            prev = h[c, k - 1] if k > 0 else h[c - 1, 11]
            out.append((key(h, c, k, prev), h[c, k]))
    return out


def strike_nll(train: list[np.ndarray], test: np.ndarray, key, alpha: float = 1.0) -> float:
    counts: dict = {}
    for h in train:
        for ctx, y in strike_items(h, key):
            counts.setdefault(ctx, [0, 0])[y] += 1
    nll = []
    for ctx, y in strike_items(test, key):
        n0, n1 = counts.get(ctx, (0, 0))
        p = (n1 + alpha) / (n0 + n1 + 2 * alpha)
        nll.append(-np.log(p if y else 1 - p))
    return float(np.mean(nll))


def gauss_rows(x: np.ndarray, f: int, mu: np.ndarray) -> np.ndarray:
    """Per scored stroke: residual, previous-stroke residual, mean residual at the same pulse
    in the last 3 cycles, pulse."""
    hit = x[..., 0] > 0
    v = x[..., f]
    ok = hit & (np.abs(v) <= 0.5) if f == 2 else hit
    r = np.where(ok, v - mu[None, :], np.nan)
    flat = r.reshape(-1)
    rows = []
    for c in range(K - 1, len(x)):
        for k in range(12):
            if not ok[c, k]:
                continue
            past = flat[max(0, c * 12 + k - 12):c * 12 + k]
            past = past[np.isfinite(past)]
            same = r[c - 3:c, k]
            same = same[np.isfinite(same)]
            rows.append((r[c, k], past[-1] if past.size else 0.0, same.mean() if same.size else 0.0, k))
    return np.array(rows)


def gauss_nll(train: list[np.ndarray], test: np.ndarray, f: int, feats: list[int]) -> float:
    allx = np.concatenate(train)
    hit = allx[..., 0] > 0
    v = allx[..., f]
    ok = hit & (np.abs(v) <= 0.5) if f == 2 else hit
    mu = np.array([v[ok[:, k], k].mean() for k in range(12)])
    tr = np.concatenate([gauss_rows(x, f, mu) for x in train])
    te = gauss_rows(test, f, mu)
    w = np.linalg.lstsq(tr[:, feats], tr[:, 0], rcond=None)[0] if feats else np.zeros(0)
    e = tr[:, 0] - tr[:, feats] @ w
    sd = np.array([e[tr[:, 3] == k].std() for k in range(12)])
    et = te[:, 0] - te[:, feats] @ w
    s = sd[te[:, 3].astype(int)]
    return float(np.mean(0.5 * (LOG2PI + 2 * np.log(s) + (et / s) ** 2)))


def run() -> list[dict]:
    events = d.load_events()
    grids = {t: gr.take_grid(events, t) for t in d.TAKES}
    solo_x = {t: g.x[:, :, SOLO] for t, g in grids.items()}
    hits = {t: (x[..., 0] > 0).astype(int) for t, x in solo_x.items()}
    rows = []
    for protocol in ("take", "piece"):
        for test in d.TAKES:
            piece = grids[test].piece
            train = [t for t in d.TAKES if t != test and (grids[t].piece == piece) == (protocol == "take")]
            for name in STRIKE_KEYS:
                row = {"protocol": protocol, "take": test, "model": f"table_{name}",
                       "nll_hit": strike_nll([hits[t] for t in train], hits[test], STRIKE_KEYS[name]),
                       "nll_delta": gauss_nll([solo_x[t] for t in train], solo_x[test], 2, GAUSS_FEATURES[name]),
                       "nll_intensity": gauss_nll([solo_x[t] for t in train], solo_x[test], 1, GAUSS_FEATURES[name])}
                rows.append(row)
    return rows


def compare(rows: list[dict], study: dict[str, str]) -> dict:
    """Mean per table, and the networks take by take against the best table for each quantity
    (chosen on the test takes' mean, which favours the tables)."""
    tab = pd.DataFrame(rows)
    out = {"mean": {}, "best_table": {}, "vs_best_table": {}}
    for protocol, path in study.items():
        net = pd.DataFrame(json.loads(Path(path).read_text())["rows"])
        net = net[net["kind"] == "prediction"].groupby(["take", "model"])[["nll_hit", "nll_delta", "nll_intensity"]].mean()
        t = tab[tab["protocol"] == protocol].set_index(["take", "model"])[["nll_hit", "nll_delta", "nll_intensity"]]
        out["mean"][protocol] = t.groupby("model").mean().round(4).to_dict(orient="index")
        means = t.groupby("model").mean()
        best = {q: str(means[q].idxmin()) for q in means.columns}
        out["best_table"][protocol] = best
        res = {}
        for m in ("GNN", "Transformer_matched", "Transformer", "MLP"):
            res[m] = {}
            for q, b in best.items():
                diff = (net.xs(m, level=1)[q] - t.xs(b, level=1)[q]).dropna()
                res[m][q] = {"better_than_table_on": int((diff < 0).sum()), "takes": int(diff.size),
                             "mean_gain": round(float(-diff.mean()), 4), "wilcoxon_p": float(wilcoxon(diff).pvalue)}
        out["vs_best_table"][protocol] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--take", default="results/study_take.json")
    ap.add_argument("--piece", default="results/study_piece.json")
    ap.add_argument("--out", default="results/study_tables.json")
    args = ap.parse_args()
    rows = run()
    summary = compare(rows, {"take": args.take, "piece": args.piece})
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    for protocol, m in summary["mean"].items():
        print(protocol)
        print(pd.DataFrame(m).T.round(3).to_string())
    for protocol, res in summary["vs_best_table"].items():
        print(protocol, summary["best_table"][protocol])
        for m, q in res.items():
            print(f"  {m:20s}", "  ".join(f"{k[4:]}: {v['better_than_table_on']}/{v['takes']} gain {v['mean_gain']:+.3f} "
                                          f"p={v['wilcoxon_p']:.4f}" for k, v in q.items()))
    print("->", args.out)


if __name__ == "__main__":
    main()
