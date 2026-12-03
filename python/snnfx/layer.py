"""Bit-accurate model of rtl/lif_layer.sv: one fully connected LIF layer.

Per time step, for each output neuron j:
    acc_j  = sum of weights w[j, i] over input neurons i that spiked
    v_j, s_j = lif_step(v_j, acc_j)

The accumulator is wide enough that it never overflows (see ``acc_width``);
saturation happens only when acc_j is added to the leaked membrane.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fixed import LIFParams, lif_step, lif_step_float, sat, to_twos


def clog2(n: int) -> int:
    return max(1, (n - 1).bit_length())


def acc_width(n_in: int, ww: int, w: int) -> int:
    """Accumulator width used by the RTL: max(W, WW + clog2(N_IN) + 1)."""
    return max(w, ww + clog2(n_in) + 1)


@dataclass
class FixedLayer:
    weights: np.ndarray          # int, shape (N_OUT, N_IN), each fits in WW bits
    p: LIFParams
    WW: int = 8
    v: np.ndarray = field(init=False)
    sop_count: int = field(init=False, default=0)

    def __post_init__(self):
        self.weights = np.asarray(self.weights, dtype=np.int64)
        lo, hi = -(1 << (self.WW - 1)), (1 << (self.WW - 1)) - 1
        if self.weights.min() < lo or self.weights.max() > hi:
            raise ValueError(f"weights do not fit in {self.WW} signed bits")
        self.v = np.zeros(self.weights.shape[0], dtype=np.int64)

    @property
    def n_out(self) -> int:
        return self.weights.shape[0]

    @property
    def n_in(self) -> int:
        return self.weights.shape[1]

    def reset(self):
        self.v[:] = 0
        self.sop_count = 0

    def step(self, in_spikes) -> np.ndarray:
        s = np.asarray(in_spikes, dtype=bool)
        out = np.zeros(self.n_out, dtype=np.int64)
        active = np.flatnonzero(s)
        self.sop_count += len(active) * self.n_out
        for j in range(self.n_out):
            acc = int(self.weights[j, active].sum())
            self.v[j], out[j] = lif_step(int(self.v[j]), acc, self.p)
        return out

    def write_hex(self, path: str):
        """Weights in row-major order (j*N_IN + i), one WW-bit hex word per line."""
        digits = (self.WW + 3) // 4
        with open(path, "w") as fh:
            for wq in self.weights.reshape(-1):
                fh.write(f"{to_twos(int(wq), self.WW):0{digits}x}\n")


@dataclass
class FloatLayer:
    weights: np.ndarray          # float, shape (N_OUT, N_IN)
    beta: float = 0.9
    threshold: float = 1.0
    reset_mode: int = 0
    v: np.ndarray = field(init=False)

    def __post_init__(self):
        self.weights = np.asarray(self.weights, dtype=np.float64)
        self.v = np.zeros(self.weights.shape[0])

    def reset(self):
        self.v[:] = 0.0

    def step(self, in_spikes) -> np.ndarray:
        cur = self.weights @ np.asarray(in_spikes, dtype=np.float64)
        out = np.zeros(len(self.v), dtype=np.int64)
        for j in range(len(self.v)):
            self.v[j], out[j] = lif_step_float(self.v[j], cur[j], self.beta,
                                               self.threshold, self.reset_mode)
        return out


def quantize_weights(w_float: np.ndarray, frac: int, ww: int) -> np.ndarray:
    """Float weights -> WW-bit signed integers sharing the membrane's F bits."""
    q = np.round(np.asarray(w_float) * (1 << frac)).astype(np.int64)
    return np.vectorize(lambda x: sat(int(x), ww))(q).astype(np.int64)
