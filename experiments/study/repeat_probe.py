"""Why do the GNN's solos repeat figures less than a real soloist? Three probes.

For each held-out take (seen-rhythm protocol, one seed), train the reference GNN as in
``run.py``, then:

1. **temperature**: generate the soloist at temperature 0.6, 0.8 and 1.0 (free running);
2. **real past**: generate each cycle from the *real* three previous cycles instead of the
   model's own (no accumulation of the model's errors);
3. **the model's own belief**: with the real past, the probability the model gives to the
   soloist repeating the previous cycle's figure exactly (product of its 12 strike
   probabilities, each pulse revealed as a copy), against how often the real soloist does.

For each generated line, the figure measures of ``repetition.py`` (exact repetition of the
previous cycle, per-pulse copy rate, copy rate after an all-copy or a changed prefix).

    python experiments/study/repeat_probe.py --parts output/repeat_probe.jsonl            # 15 takes, ~1.5 h on 2 threads
    python experiments/study/repeat_probe.py --summarise output/repeat_probe.jsonl --out results/study_repeat_probe.json
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from djembe import archs, solo, solo_seq
from djembe import dataset as d
from djembe import grid as gr

K = 4
GRAPH = {"position": "full", "helix": True}
TEMPERATURES = (0.6, 0.8, 1.0)


def _forward(model, w, k, hit, delta, inten) -> list[float]:
    node = solo._solo_nodes(w.x.shape[0])
    b = solo._collate([w.reveal(k, hit, delta, inten)], [w.present], K, GRAPH["position"], GRAPH["helix"], "cpu")
    with torch.no_grad():
        return [float(o[node[k]]) for o in model(b["x"], b["edges"])]


def generate_real_past(model, real: gr.TakeGrid, rng, temperature: float = 1.0) -> gr.TakeGrid:
    """Each cycle drawn pulse by pulse from the real three previous cycles."""
    g = replace(real, x=real.x.copy())
    for t in range(K - 1, g.x.shape[0]):
        w = solo_seq.seq_window(real, t, K, True)
        hit, delta, inten = (np.zeros(12, np.float32) for _ in range(3))
        for k in range(12):
            logit, dm, dls, im, ils = _forward(model, w, k, hit, delta, inten)
            if rng.random() < 1 / (1 + np.exp(-logit / temperature)):
                hit[k] = 1.0
                delta[k] = np.clip(rng.normal(dm, np.exp(dls)), -0.5, 0.5)
                inten[k] = rng.normal(im, np.exp(ils))
        g.x[t, :, solo.SOLO] = np.stack([hit, hit * inten, hit * delta], -1)
    return g


def repeat_belief(model, real: gr.TakeGrid) -> list[tuple[float, bool]]:
    """Per target cycle: model probability of an exact repeat of the previous figure, and
    whether the real soloist repeated it."""
    out = []
    for t in range(K - 1, real.x.shape[0]):
        w = solo_seq.seq_window(real, t, K, True)
        prev = real.x[t - 1, :, solo.SOLO].astype(np.float32)
        hit = np.zeros(12, np.float32)
        logp = 0.0
        for k in range(12):
            p = 1 / (1 + np.exp(-_forward(model, w, k, hit, prev[:, 2], prev[:, 1])[0]))
            logp += np.log(p if prev[k, 0] > 0 else 1 - p)
            hit[k] = prev[k, 0] > 0
        out.append((float(np.exp(logp)), bool(((real.x[t, :, solo.SOLO, 0] > 0) == (prev[:, 0] > 0)).all())))
    return out


def figure_measures(g: gr.TakeGrid) -> dict:
    h = g.x[:, :, solo.SOLO, 0] > 0
    eq = h[K - 1:] == h[K - 2:-1]
    same, diff = [], []
    for row in eq:
        for k in range(1, 12):
            (same if row[:k].all() else diff).append(row[k])
    return {"exact_repeat_prev": float(eq.all(1).mean()), "pulse_copy": float(eq.mean()),
            "copy_if_copied": float(np.mean(same)) if same else float("nan"),
            "copy_if_changed": float(np.mean(diff)) if diff else float("nan")}


def run(parts: Path, seed: int, epochs: int, takes: list[str]) -> None:
    torch.set_num_threads(2)
    events = d.load_events()
    grids = {t: gr.take_grid(events, t) for t in d.TAKES}
    for test in takes:
        t0 = time.time()
        train = [t for t in d.TAKES if t != test]
        windows = [solo_seq.seq_window(grids[t], c, K, True) for t in train for c in range(K - 1, grids[t].x.shape[0])]
        model = solo_seq.train(windows, K=K, seed=seed, epochs=epochs, device="cpu",
                               model_fn=archs.graph_factory(**archs.GNN_VARIANTS["GNN"]), **GRAPH)
        model.eval()
        real = grids[test]
        rec = {"take": test, "seed": seed, "real": figure_measures(real)}
        for T in TEMPERATURES:
            g = solo_seq.generate(real, model, K=K, piece_input=True, rng=np.random.default_rng(1000 + seed),
                                  temperature=T, **GRAPH)
            rec[f"free_T{T}"] = figure_measures(g)
        rec["real_past_T1.0"] = figure_measures(generate_real_past(model, real, np.random.default_rng(1000 + seed)))
        belief = repeat_belief(model, real)
        rec["belief"] = {"mean": float(np.mean([p for p, _ in belief])),
                         "on_repeats": float(np.mean([p for p, a in belief if a])),
                         "on_others": float(np.mean([p for p, a in belief if not a])),
                         "actual_rate": float(np.mean([a for _, a in belief]))}
        rec["seconds"] = time.time() - t0
        with open(parts, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(test, f"{rec['seconds']:.0f} s", rec["belief"], flush=True)


def summarise(parts: Path, out: Path) -> dict:
    recs = [json.loads(line) for line in parts.read_text().splitlines() if line.strip()]
    rows = []
    for r in recs:
        for cond in [k for k in r if k == "real" or k.startswith(("free_", "real_past"))]:
            rows.append({"take": r["take"], "condition": cond, **r[cond]})
    df = pd.DataFrame(rows)
    summary = {"n_takes": len(recs),
               "figures": df.groupby("condition").mean(numeric_only=True).round(4).to_dict(orient="index"),
               "belief": pd.DataFrame([r["belief"] for r in recs]).mean().round(4).to_dict()}
    out.write_text(json.dumps({"summary": summary, "takes": recs}, indent=1))
    print(pd.DataFrame(summary["figures"]).T.to_string())
    print(summary["belief"])
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", type=Path, help="run the probes, appending one JSON line per take to this file")
    ap.add_argument("--summarise", type=Path, help="summarise a parts file")
    ap.add_argument("--out", type=Path, default=Path("results/study_repeat_probe.json"))
    ap.add_argument("--takes", nargs="+", default=list(d.TAKES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()
    if args.parts:
        run(args.parts, args.seed, args.epochs, args.takes)
    if args.summarise:
        summarise(args.summarise, args.out)


if __name__ == "__main__":
    main()
