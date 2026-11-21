"""Archived with djembe.gen_eval (J5 generation measures). Runs at tag v0.3-exploration."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
pytest.importorskip("torch")

from djembe import gen_eval as ge  # noqa: E402
from test_generate import synthetic_grid  # noqa: E402


def test_compare_is_zero_against_itself():
    real = synthetic_grid(n_cycles=40)
    train = [synthetic_grid("Maraka_2", n_cycles=12, seed=2), synthetic_grid("Woloso_1", n_cycles=12, seed=4)]
    rec = ge.train_recogniser(train)
    m = ge.compare(real, real, train, rec, start_gen=3, start_real=3)
    assert m["profile_l1"] == 0 and m["density_ratio"] == pytest.approx(1)
    assert m["timing_w1"] == 0 and m["intensity_w1"] == 0


def test_novelty_of_a_training_take_is_zero():
    t = synthetic_grid("Maraka_2", seed=2)
    nov, copy = ge.novelty(t, [t], 0)
    assert nov == 0 and copy == 1
