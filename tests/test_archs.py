"""Architectures of the study: graph-model variants and the flat MLP, on the soloist task."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")

from djembe import archs, gnn, solo, solo_seq  # noqa: E402
from djembe.grid import position_features  # noqa: E402
from test_generate import synthetic_grid  # noqa: E402

N_IN = gnn.n_base_features() + position_features("full", 1).shape[1]


def batch(k=5):
    g = synthetic_grid(n_cycles=8)
    ws = [solo_seq.seq_window(g, t, 4) for t in (4, 6)]
    b = solo._collate([w.reveal(k) for w in ws], [w.present for w in ws], 4, "full", True, "cpu")
    return g, ws, b


def test_reference_variant_is_the_solo_gnn():
    torch.manual_seed(0)
    ref = solo_seq.SoloGNN(N_IN).eval()
    net = archs.graph_factory()(N_IN).eval()
    net.load_state_dict(ref.state_dict())
    _, _, b = batch()
    for a, c in zip(ref(b["x"], b["edges"]), net(b["x"], b["edges"])):
        assert torch.allclose(a, c, atol=1e-6)


@pytest.mark.parametrize("name", list(archs.GNN_VARIANTS))
def test_every_variant_runs_and_trains(name):
    g, ws, b = batch()
    out = archs.graph_factory(**archs.GNN_VARIANTS[name])(N_IN)(b["x"], b["edges"])
    assert len(out) == 5 and all(o.shape == (b["x"].shape[0],) and torch.isfinite(o).all() for o in out)
    m = solo_seq.train(ws, epochs=1, model_fn=archs.graph_factory(**archs.GNN_VARIANTS[name]))
    assert np.isfinite(solo_seq.score(m, ws)["nll_hit"])


def test_attention_weights_sum_to_one_per_node():
    layer = archs.GraphLayer(8, 1, "attn")
    h = torch.randn(5, 8)
    e = torch.tensor([[0, 1, 2, 3], [4, 4, 4, 0]])
    hw = layer.rel[0](h)
    agg = layer._aggregate(torch.ones(4, 8), e[0], e[1], 5, 0, hw)
    assert torch.allclose(agg[4], torch.ones(8)) and torch.allclose(agg[0], torch.ones(8))
    assert torch.allclose(agg[1:4], torch.zeros(3, 8))


def test_removed_edge_type_is_never_used():
    _, _, b = batch()
    net = archs.graph_factory(edges=("next_pulse", "prev_cycle"))(N_IN).eval()
    edges = list(b["edges"])
    edges[1] = edges[1][:, :0]                                      # drop every same-pulse edge
    for a, c in zip(net(b["x"], b["edges"]), net(b["x"], edges)):
        assert torch.allclose(a, c)


def test_mlp_writes_only_the_target_soloist_and_ignores_hidden_values():
    torch.manual_seed(0)
    g, ws, b = batch(k=5)
    mlp = archs.mlp_factory()(N_IN).eval()
    assert 50_000 < archs.n_params(mlp) < 65_000                    # the graph model's size (56 k)
    out = mlp(b["x"], b["edges"])
    n = solo.N_NODES_CYCLE * 4
    nodes = solo._solo_nodes(n)
    other = np.setdiff1d(np.arange(n), nodes)
    assert not out[1][other].any() and out[1][nodes].abs().sum() > 0
    m = solo_seq.train(ws, epochs=1, model_fn=archs.mlp_factory())
    gen = solo_seq.generate(g, m, rng=np.random.default_rng(0))
    assert np.array_equal(gen.x[:, :, 1:], g.x[:, :, 1:]) and np.array_equal(gen.x[:3], g.x[:3])
