"""Architectures compared on the stroke-by-stroke soloist task (``djembe.solo_seq``).

Every model here takes the same input as the graph model of ``djembe.solo_seq`` (the
node features of a window of K cycles, soloist pulses revealed up to k-1) and returns,
per node, the same five numbers: a strike logit, then mean and log-spread of the
offset and of the intensity. Training, scoring and generation are those of
``djembe.solo_seq`` (``train(..., model_fn=...)``), so differences come from the
architecture only.

``GraphNet``: message passing on the cycle graph, with the design choices exposed:
- ``aggr``: how a node combines the messages of one edge type: ``"mean"`` (the
  reference, as in ``djembe.gnn``), ``"sum"``, ``"max"``, or ``"attn"`` (attention
  weights over the neighbours, GAT style: a learned score per edge, softmax over the
  in-neighbours of the node);
- ``relational``: one weight matrix per edge type (next pulse, same pulse, previous
  cycle), as in an R-GCN, or one matrix shared by all edges (a plain GCN/GraphSAGE
  layer that cannot tell a neighbour in time from a neighbour in the ensemble);
- ``edges``: which edge types are used (to remove one);
- ``layers`` (depth: how many hops information travels) and ``dim`` (width).
With ``aggr="mean"``, ``relational=True`` and every edge type it computes exactly the
``djembe.solo_seq.SoloGNN`` function (same parameter names, checked by a test).

``FlatMLP``: the classical baseline without any structure. The window is flattened
into one vector (strike, intensity, offset and "known" flag of every node, plus the
piece, the sections, the cycle durations and which drums are present) and a
multilayer perceptron outputs the 12 soloist pulses of the target cycle at once (5
numbers each). It sees exactly the same information as the graph model but must learn
from 15 takes which inputs relate to which output.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from djembe import solo
from djembe.grid import EDGE_TYPES

N_OUT = 5


def _heads(o: torch.Tensor):
    return o[:, 0], o[:, 1], o[:, 2].clamp(-5, 2), o[:, 3], o[:, 4].clamp(-5, 2)


class GraphLayer(nn.Module):
    def __init__(self, dim: int, n_rel: int, aggr: str = "mean", relational: bool = True):
        super().__init__()
        self.aggr, self.relational = aggr, relational
        self.self_lin = nn.Linear(dim, dim)
        self.rel = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(n_rel if relational else 1))
        if aggr == "attn":
            self.att_src = nn.Parameter(torch.randn(len(self.rel), dim) * 0.1)
            self.att_dst = nn.Parameter(torch.randn(len(self.rel), dim) * 0.1)
        self.norm = nn.LayerNorm(dim)

    def _aggregate(self, msg, src, dst, n, r, hw):
        if self.aggr == "sum":
            return torch.zeros(n, msg.shape[1], device=msg.device).index_add_(0, dst, msg)
        if self.aggr == "max":
            idx = dst[:, None].expand(-1, msg.shape[1])
            return torch.zeros(n, msg.shape[1], device=msg.device).scatter_reduce(0, idx, msg, "amax",
                                                                                  include_self=False)
        if self.aggr == "attn":
            s = F.leaky_relu((hw[src] * self.att_src[r]).sum(1) + (hw[dst] * self.att_dst[r]).sum(1), 0.2)
            m = torch.full((n,), -1e9, device=msg.device).scatter_reduce(0, dst, s, "amax", include_self=True)
            w = torch.exp(s - m[dst])
            den = torch.zeros(n, device=msg.device).index_add_(0, dst, w).clamp(min=1e-9)
            return torch.zeros(n, msg.shape[1], device=msg.device).index_add_(0, dst, msg * (w / den[dst])[:, None])
        ones = torch.ones(src.shape[0], device=msg.device)
        deg = torch.zeros(n, device=msg.device).index_add_(0, dst, ones).clamp(min=1.0)
        return torch.zeros(n, msg.shape[1], device=msg.device).index_add_(0, dst, msg) / deg[:, None]

    def forward(self, h, edges):
        out = self.self_lin(h)
        groups = list(enumerate(edges)) if self.relational else [(0, torch.cat(edges, 1))] if edges else []
        for r, e in groups:
            hw = self.rel[r](h)
            out = out + self._aggregate(hw[e[0]], e[0], e[1], h.shape[0], r, hw)
        return self.norm(h + F.gelu(out))


class GraphNet(nn.Module):
    def __init__(self, n_in: int, dim: int = 64, layers: int = 3, dropout: float = 0.1, aggr: str = "mean",
                 relational: bool = True, edges: tuple = EDGE_TYPES):
        super().__init__()
        self.keep = [EDGE_TYPES.index(e) for e in edges]
        self.inp = nn.Sequential(nn.Linear(n_in, dim), nn.GELU(), nn.Linear(dim, dim))
        self.layers = nn.ModuleList(GraphLayer(dim, len(self.keep), aggr, relational) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(dim, N_OUT)

    def forward(self, x, edges, prior=None):
        e = [edges[i] for i in self.keep]
        h = self.inp(x)
        for layer in self.layers:
            h = self.drop(layer(h, e))
        return _heads(self.head(h))


# Column layout of the node features (djembe.gnn.make_windows): 0 hit, 1 intensity, 2 offset, 3 known,
# 4 present, 5:9 drum, 9:12 piece, 12:16 section, 16 log cycle duration.
NODE_COLS = slice(0, 4)


class FlatMLP(nn.Module):
    def __init__(self, K: int = 4, hidden: int = 64, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.n_nodes = K * solo.N_NODES_CYCLE
        self.K = K
        self.solo_nodes = torch.as_tensor(solo._solo_nodes(self.n_nodes))
        n_in = self.n_nodes * 4 + 3 + K * 4 + K + 4
        sizes = [n_in] + [hidden] * layers
        blocks = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            blocks += [nn.Linear(a, b), nn.GELU(), nn.Dropout(dropout)]
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(sizes[-1], 12 * N_OUT)

    def flat_input(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0] // self.n_nodes
        X = x.view(B, self.n_nodes, -1)
        first = X[:, ::solo.N_NODES_CYCLE]                         # first node of each cycle
        return torch.cat([X[:, :, NODE_COLS].reshape(B, -1), X[:, 0, 9:12], first[:, :, 12:16].reshape(B, -1),
                          first[:, :, 16], X[:, :4, 4]], 1)

    def forward(self, x, edges=None, prior=None):
        B = x.shape[0] // self.n_nodes
        o = self.head(self.body(self.flat_input(x))).view(B, 12, N_OUT)
        full = torch.zeros(B, self.n_nodes, N_OUT, device=x.device)
        full[:, self.solo_nodes.to(x.device)] = o
        return _heads(full.view(-1, N_OUT))


def n_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


# The design study: the reference graph model and one change at a time.
GNN_REFERENCE = {"aggr": "mean", "relational": True, "edges": EDGE_TYPES, "layers": 3, "dim": 64}
GNN_VARIANTS = {
    "GNN": {},
    "GNN_sum": {"aggr": "sum"},
    "GNN_max": {"aggr": "max"},
    "GNN_attn": {"aggr": "attn"},
    "GNN_shared": {"relational": False},
    "GNN_no_next_pulse": {"edges": ("same_pulse", "prev_cycle")},
    "GNN_no_same_pulse": {"edges": ("next_pulse", "prev_cycle")},
    "GNN_no_prev_cycle": {"edges": ("next_pulse", "same_pulse")},
    "GNN_L1": {"layers": 1},
    "GNN_L2": {"layers": 2},
    "GNN_L4": {"layers": 4},
    "GNN_L6": {"layers": 6},
    "GNN_d32": {"dim": 32},
    "GNN_d128": {"dim": 128},
}


def graph_factory(**change):
    cfg = {**GNN_REFERENCE, **change}
    return lambda n_in: GraphNet(n_in, dim=cfg["dim"], layers=cfg["layers"], aggr=cfg["aggr"],
                                 relational=cfg["relational"], edges=tuple(cfg["edges"]))


def mlp_factory(K: int = 4, hidden: int = 64, layers: int = 2):
    return lambda n_in: FlatMLP(K, hidden, layers)
