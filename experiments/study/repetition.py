"""How the real and the generated soloists repeat their figures.

A figure is the soloist's strike pattern in one cycle (12 strike-or-not values). For the
real soloist of every take and for every generated soloist saved by ``run.py
--save-dir`` (families group, both protocols), from the fourth cycle on:

- ``pulse_copy``: share of pulses where the soloist does what it did at the same pulse
  one cycle earlier;
- ``exact_repeat_prev``: share of cycles identical to the previous one;
- ``independent_repeat``: what ``exact_repeat_prev`` would be if the 12 pulses were copied
  independently (``pulse_copy ** 12``);
- ``copy_if_copied`` / ``copy_if_changed``: probability of copying pulse k when pulses
  0..k-1 of the cycle were all copied, or when at least one was changed (a soloist who
  decides on whole figures has a large gap);
- ``nearest_changes``: distribution of the number of pulses that differ between a cycle and
  the closest of the 3 previous cycles (0 = exact repetition of a recent figure);
- ``self_return`` and the lag of the most recent identical figure (within the 3 cycles a
  model can see, or further back).

    python experiments/study/repetition.py --grids output/study --out results/study_repetition.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from djembe import dataset as d
from djembe import grid as gr
from djembe.solo import SOLO

K = 4
MAX_CHANGES = 6


def measures(h: np.ndarray) -> dict:
    """``h``: (cycles, 12) strikes, the first K-1 cycles being context."""
    h = h.astype(bool)
    eq = h[K - 1:] == h[K - 2:-1]
    same, diff = [], []
    for row in eq:
        for k in range(1, 12):
            (same if row[:k].all() else diff).append(row[k])
    nearest = np.array([min(int((h[c] != h[c - L]).sum()) for L in (1, 2, 3)) for c in range(K - 1, len(h))])
    lag = []
    for c in range(K - 1, len(h)):
        hits = [L for L in range(1, c + 1) if (h[c] == h[c - L]).all()]
        lag.append(hits[0] if hits else 0)
    lag = np.array(lag)
    out = {"pulse_copy": float(eq.mean()), "exact_repeat_prev": float(eq.all(1).mean()),
           "independent_repeat": float(eq.mean() ** 12),
           "copy_if_copied": float(np.mean(same)) if same else float("nan"),
           "copy_if_changed": float(np.mean(diff)) if diff else float("nan"),
           "self_return": float((lag > 0).mean()), "return_within_3": float(((lag > 0) & (lag <= 3)).mean()),
           "return_beyond_3": float((lag > 3).mean()), "density": float(h[K - 1:].mean())}
    for n in range(MAX_CHANGES + 1):
        out[f"nearest_{n}"] = float((nearest == n).mean() if n < MAX_CHANGES else (nearest >= n).mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grids", default="output/study", help="folder holding the saved grids (searched recursively)")
    ap.add_argument("--out", default="results/study_repetition.json")
    args = ap.parse_args()
    events = d.load_events()
    rows = []
    for t in d.TAKES:
        g = gr.take_grid(events, t)
        rows.append({"protocol": "real", "take": t, "seed": -1, "model": "real", **measures(g.x[:, :, SOLO, 0] > 0)})
    pat = re.compile(r"^(take|piece)_(\w+?_\d)_s(\d+)_(.+)\.npz$")
    for f in sorted(Path(args.grids).rglob("*.npz")):
        m = pat.match(f.name)
        if not m or "families" not in str(f.parent.parent.parent.name):
            continue
        z = np.load(f)
        rows.append({"protocol": m[1], "take": m[2], "seed": int(m[3]), "model": m[4],
                     **measures(z["x"][:, :, SOLO, 0] > 0)})
    df = pd.DataFrame(rows)
    per_take = df.groupby(["protocol", "model", "take"]).mean(numeric_only=True).drop(columns="seed")
    summary = per_take.groupby(["protocol", "model"]).mean().round(4)
    print(summary[["pulse_copy", "exact_repeat_prev", "independent_repeat", "copy_if_copied", "copy_if_changed",
                   "nearest_0", "nearest_1", "nearest_2", "self_return", "return_beyond_3"]].to_string())
    out = {"summary": {f"{p}/{m}": v for (p, m), v in summary.to_dict(orient="index").items()},
           "rows": df.to_dict(orient="records")}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("->", args.out)


if __name__ == "__main__":
    main()
