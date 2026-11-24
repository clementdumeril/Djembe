"""Analyses of the study: echo tables and repetition of figures, on synthetic lines."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "study"))

import repetition  # noqa: E402
import tables  # noqa: E402


def test_repetition_of_a_constant_figure():
    h = np.tile(np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0]), (20, 1))
    m = repetition.measures(h)
    assert m["exact_repeat_prev"] == 1.0 and m["pulse_copy"] == 1.0 and m["copy_if_copied"] == 1.0
    assert m["nearest_0"] == 1.0 and m["self_return"] == 1.0 and m["return_beyond_3"] == 0.0


def test_repetition_of_independent_pulses_is_rare():
    rng = np.random.default_rng(0)
    m = repetition.measures(rng.random((400, 12)) < 0.5)
    assert m["exact_repeat_prev"] < 0.01
    assert abs(m["copy_if_copied"] - m["copy_if_changed"]) < 0.05      # no whole-figure decisions


def test_echo_table_learns_a_repeating_soloist():
    rng = np.random.default_rng(1)
    figures = [rng.random(12) < 0.6 for _ in range(4)]

    def take(n):                     # a soloist that keeps each figure for 8 cycles
        return np.array([figures[(c // 8) % 4] for c in range(n)]).astype(int)

    train, test = [take(64), take(48)], take(40)
    echo = tables.strike_nll(train, test, tables.STRIKE_KEYS["echo_cycle"])
    position = tables.strike_nll(train, test, tables.STRIKE_KEYS["position"])
    assert echo < 0.5 * position


def test_gaussian_tables_score_offsets():
    rng = np.random.default_rng(2)

    def take(n):                     # offsets that persist at each pulse from cycle to cycle
        x = np.zeros((n, 12, 3), np.float32)
        x[..., 0] = 1.0
        x[..., 2] = np.cumsum(rng.normal(0, 0.02, (n, 12)), axis=0).clip(-0.4, 0.4)
        x[..., 1] = rng.normal(0, 1, (n, 12))
        return x

    train, test = [take(80), take(80)], take(60)
    assert tables.gauss_nll(train, test, 2, [2]) < tables.gauss_nll(train, test, 2, [])
