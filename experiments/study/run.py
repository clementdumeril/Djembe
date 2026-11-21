"""The study: graph network, MLP and transformer on the soloist, then a design study of the graph network.

Corpus -> cycle grid -> a model of the soloist (jembe 1) stroke by stroke over the real
accompaniment -> generated solos -> analyses. Every network gets the same windows (K
cycles, the last one the target), the same factorisation (strike of pulse k, then
offset and intensity given it strikes, from the context, the whole accompaniment and
the soloist's pulses before k), the same training (40 epochs, AdamW, random prefixes)
and is scored on the same strokes.

Model families:
- ``GNN``: relational message passing on the cycle graph (``djembe.archs.GraphNet``,
  56 k parameters, identical to the J6 graph model);
- ``MLP``: the window flattened into one vector, a two-layer perceptron (59 k);
- ``Transformer_matched`` (60 k) and ``Transformer`` (181 k): encoder over the
  accompaniment, causal decoder over the soloist, relative attention;
- ``B1_position`` and ``B2_markov``: reference models without learning.

Design study of the graph network, one change at a time from ``GNN``
(``djembe.archs.GNN_VARIANTS``): aggregation (sum, max, attention), one weight matrix
shared by all edge types, each edge type removed, depth (1, 2, 4, 6 layers), width (32,
128).

Protocols: ``take`` (leave-one-take-out, piece given) and ``piece`` (leave-one-piece-out,
no piece input: the soloist of a rhythm never heard). One task = (test unit, seed).

Generation at temperature 1 for every model, from 3 real cycles, compared with the real
soloist by ``djembe.solo.compare`` (strike profile, timing, intensities, figures,
groove measures).

    python experiments/study/run.py --protocol take --index 0 --epochs 2 --models GNN MLP    # quick check
    python experiments/study/run.py --protocol piece --count                                 # -> 9
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from djembe import archs
from djembe import dataset as d
from djembe import grid as gr
from djembe import solo, solo_seq
from djembe import transformer as tf
from djembe.baselines import MarkovModel, PositionModel

ROOT = Path(__file__).resolve().parents[2]
GRAPH = {"position": "full", "helix": True}
TRANSFORMERS = {"Transformer": {}, "Transformer_matched": {"dim": 36, "ff": 72}}
FAMILIES = ["GNN", "MLP", *TRANSFORMERS]
ALL_MODELS = FAMILIES + [m for m in archs.GNN_VARIANTS if m != "GNN"]


def tasks(protocol: str, seeds: list[int]) -> list[tuple[str, int]]:
    units = list(d.PIECES) if protocol == "piece" else list(d.TAKES)
    return [(u, s) for s in seeds for u in units]


def factory(name: str, K: int):
    return archs.mlp_factory(K) if name == "MLP" else archs.graph_factory(**archs.GNN_VARIANTS[name])


def solo_scores(model, g: gr.TakeGrid, K: int) -> dict:
    out = model.nll(g)
    res = {}
    for key in ("hit", "delta", "intensity"):
        keep = (out[key + "_cyc"] >= K - 1) & (out[key + "_inst"] == solo.SOLO)
        res[f"nll_{key}"] = float(out[key][keep].mean())
        res[f"n_{key}"] = int(keep.sum())
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--protocol", choices=("take", "piece"), required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--index", type=int)
    group.add_argument("--count", action="store_true")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--references", action=argparse.BooleanOptionalAction, default=True,
                    help="also score and generate with B1/B2 and the real soloist")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    todo = tasks(args.protocol, args.seeds)
    if args.count:
        print(len(todo))
        return
    unit, seed = todo[args.index]
    K, piece_input = args.K, args.protocol == "take"

    events = d.load_events()
    grids = {t: gr.take_grid(events, t) for t in d.TAKES}
    if args.protocol == "piece":
        test_takes = [t for t in d.TAKES if grids[t].piece == unit]
        train_takes = [t for t in d.TAKES if grids[t].piece != unit]
        pooled = lambda g: replace(g, piece="any")
    else:
        test_takes = [unit]
        train_takes = [t for t in d.TAKES if t != unit]
        pooled = lambda g: g
    train_grids = [grids[t] for t in train_takes]
    windows_of = lambda make, takes: [make(grids[t], c, K, piece_input) for t in takes
                                      for c in range(K - 1, grids[t].x.shape[0])]
    seq_train = windows_of(solo_seq.seq_window, train_takes)

    models, info = {}, {}
    for name in args.models:
        t0 = time.time()
        if name in TRANSFORMERS:
            models[name] = tf.train(windows_of(tf.tok_window, train_takes), K=K, seed=seed, epochs=args.epochs,
                                    device=args.device, **TRANSFORMERS[name])
        else:
            models[name] = solo_seq.train(seq_train, K=K, seed=seed, epochs=args.epochs, device=args.device,
                                          model_fn=factory(name, K), **GRAPH)
        info[name] = {"params": tf.n_params(models[name]), "train_s": time.time() - t0}
        print(f"trained {name:20s} {info[name]['params']:7d} params {info[name]['train_s']:6.0f} s", flush=True)

    b1 = PositionModel().fit([pooled(g) for g in train_grids]) if args.references else None
    b2 = MarkovModel(memory_scope="stroke").fit([pooled(g) for g in train_grids]) if args.references else None
    common_run = {"protocol": args.protocol, "unit": unit, "seed": seed, "train_takes": train_takes}
    rows = []
    for test in test_takes:
        real = grids[test]
        common = {**common_run, "take": test, "piece": real.piece}
        mine = []
        for name, m in models.items():
            if name in TRANSFORMERS:
                s = tf.score(m, windows_of(tf.tok_window, [test]), device=args.device)
            else:
                s = solo_seq.score(m, windows_of(solo_seq.seq_window, [test]), K=K, device=args.device, **GRAPH)
            mine.append({**common, "kind": "prediction", "model": name, **info[name], **s})
        if args.references:
            mine.append({**common, "kind": "prediction", "model": "B2_markov", **solo_scores(b2, pooled(real), K)})
            mine.append({**common, "kind": "prediction", "model": "B1_position", **solo_scores(b1, pooled(real), K)})

        generated = {}
        for name, m in models.items():
            rng = np.random.default_rng(1000 + seed)                  # same draws for every model
            if name in TRANSFORMERS:
                generated[name] = tf.generate(real, m, K=K, piece_input=piece_input, rng=rng, device=args.device)
            else:
                generated[name] = solo_seq.generate(real, m, K=K, piece_input=piece_input, rng=rng,
                                                    device=args.device, **GRAPH)
        if args.references:
            generated["Markov_B2"] = replace(solo.generate_markov(pooled(real), b2, K=K,
                                                                  rng=np.random.default_rng(1000 + seed)),
                                             piece=real.piece)
        for name, g in generated.items():
            mine.append({**common, "kind": "generation", "model": name,
                         **solo.compare(g, real, train_grids, start_gen=K - 1, start_real=K - 1)})
        if args.references:
            mine.append({**common, "kind": "generation", "model": "real_heldout",
                         **solo.compare(real, real, train_grids, start_gen=K - 1, start_real=K - 1)})
        if args.save_dir:
            out = Path(args.save_dir)
            out.mkdir(parents=True, exist_ok=True)
            for name, g in generated.items():
                np.savez_compressed(out / f"{args.protocol}_{test}_s{seed}_{name}.npz", x=g.x, log_T=g.log_T,
                                    present=g.present, piece=real.piece, n_context=K - 1)
        for r in mine:
            keys = [k for k in ("nll_hit", "nll_delta", "nll_intensity", "self_return", "distinct_rate") if k in r]
            print(test, r["kind"][:4], f"{r['model']:20s}", " ".join(f"{k}={r[k]:.3f}" for k in keys), flush=True)
        rows += mine

    out = Path(args.out or ROOT / "results" / f"study_{args.protocol}_{unit}_s{seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows}, indent=1))
    print("->", out)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
