"""Unit tests for the Python golden model (no simulator needed)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from snnfx import (LIFParams, lif_step, lif_step_float, sat, to_fixed,
                   from_fixed, FixedLayer, FloatLayer, quantize_weights,
                   LEAK_SHIFT, RESET_SUBTRACT)


def test_sat_limits():
    assert sat(40000, 16) == 32767
    assert sat(-40000, 16) == -32768
    assert sat(123, 16) == 123


def test_arithmetic_shift_is_floor():
    p = LIFParams(LEAK_MODE=LEAK_SHIFT, SHIFT_K=2, THRESH_Q=10_000)
    # -5 >>> 2 = -2 (floor), so v_leak = -5 - (-2) = -3
    assert lif_step(-5, 0, p) == (-3, 0)


def test_spike_and_reset_modes():
    p0 = LIFParams(DECAY_Q=256, DB=8, THRESH_Q=256)     # beta = 1.0
    assert lif_step(200, 100, p0) == (0, 1)              # reset to zero
    p1 = LIFParams(DECAY_Q=256, DB=8, THRESH_Q=256, RESET_MODE=RESET_SUBTRACT)
    assert lif_step(200, 100, p1) == (44, 1)             # 300 - 256


def test_saturation_on_integrate():
    p = LIFParams(W=8, F=4, DECAY_Q=255, DB=8, THRESH_Q=127)
    v, s = lif_step(120, 100, p)
    assert s == 1 and v == 0                             # 127 saturates, fires


def test_fixed_tracks_float_at_high_precision():
    rng = np.random.default_rng(0)
    p = LIFParams.from_real(W=24, F=16, beta=0.9, threshold=1.0, DB=16)
    vq, vf = 0, 0.0
    agree = 0
    for _ in range(500):
        x = float(rng.uniform(0, 0.3))
        vq, sq = lif_step(vq, to_fixed(x, p.F, p.W), p)
        vf, sf = lif_step_float(vf, x, p.beta, 1.0)
        agree += sq == sf
        if sq == sf:
            assert abs(from_fixed(vq, p.F) - vf) < 1e-2
            # resync after any rare threshold-edge divergence
        else:
            vf = from_fixed(vq, p.F)
    assert agree >= 495


def test_layer_matches_manual_loop():
    rng = np.random.default_rng(1)
    p = LIFParams()
    w = rng.integers(-128, 128, size=(4, 10))
    layer = FixedLayer(w, p, WW=8)
    v = np.zeros(4, dtype=int)
    for _ in range(20):
        s = rng.random(10) < 0.3
        out = layer.step(s)
        for j in range(4):
            v[j], sj = lif_step(int(v[j]), int(w[j, s].sum()), p)
            assert out[j] == sj
    assert list(layer.v) == list(v)


def test_quantized_layer_close_to_float():
    rng = np.random.default_rng(2)
    wf = rng.normal(0, 0.25, size=(8, 32))
    p = LIFParams.from_real(W=16, F=8, beta=0.9, threshold=1.0)
    fx = FixedLayer(quantize_weights(wf, p.F, 10), p, WW=10)
    fl = FloatLayer(wf, beta=p.beta, threshold=1.0)
    spikes = rng.random((200, 32)) < 0.2
    cq = sum(fx.step(s).sum() for s in spikes)
    cf = sum(fl.step(s).sum() for s in spikes)
    assert abs(cq - cf) <= max(3, 0.1 * cf)
