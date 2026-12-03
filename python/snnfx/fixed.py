"""Bit-accurate fixed-point Leaky Integrate-and-Fire (LIF) model.

This module is the "golden model" for the RTL in ../../rtl. Every arithmetic
step here mirrors the hardware exactly, so a cocotb testbench can compare the
two bit for bit.

Number format
-------------
Membrane potential, input current and threshold are signed two's complement
integers of width ``W`` with ``F`` fractional bits (Q(W-F).F). A real value x
is stored as round(x * 2**F).

One time step (identical in Python and Verilog)
-----------------------------------------------
1. Leak
   * multiply mode (LEAK_MODE=0):  v_leak = (v * DECAY_Q) >>> DB
     DECAY_Q is an unsigned DB-bit fraction, beta ~= DECAY_Q / 2**DB.
   * shift mode    (LEAK_MODE=1):  v_leak = v - (v >>> K)
     multiplier-free, beta = 1 - 2**-K.
   ``>>>`` is an arithmetic shift (floor), which is what Python's ``>>`` does.
2. Integrate with saturation:  v_int = sat_W(v_leak + i_in)
3. Fire:                      spike = v_int >= THRESH_Q
4. Reset (only when spiking)
   * zero     (RESET_MODE=0): v = 0
   * subtract (RESET_MODE=1): v = v_int - THRESH_Q
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math


LEAK_MULTIPLY = 0
LEAK_SHIFT = 1
RESET_ZERO = 0
RESET_SUBTRACT = 1


def sat(x: int, width: int) -> int:
    """Clamp an integer to the signed range of ``width`` bits."""
    hi = (1 << (width - 1)) - 1
    lo = -(1 << (width - 1))
    return hi if x > hi else lo if x < lo else x


def to_fixed(x: float, frac: int, width: int) -> int:
    """Real value -> saturated signed fixed-point integer (round to nearest)."""
    return sat(int(round(x * (1 << frac))), width)


def from_fixed(q: int, frac: int) -> float:
    return q / (1 << frac)


def to_twos(q: int, width: int) -> int:
    """Signed integer -> unsigned bit pattern (for hex files and cocotb)."""
    return q & ((1 << width) - 1)


@dataclass(frozen=True)
class LIFParams:
    """Hardware parameters. Names match the Verilog parameters."""

    W: int = 16            # membrane width (bits)
    F: int = 8             # fractional bits
    LEAK_MODE: int = LEAK_MULTIPLY
    DB: int = 8            # bits of the decay fraction (multiply mode)
    DECAY_Q: int = 230     # beta = DECAY_Q / 2**DB  (230/256 ~= 0.898)
    SHIFT_K: int = 3       # shift mode: beta = 1 - 2**-K
    THRESH_Q: int = 256    # threshold in fixed point (1.0 when F=8)
    RESET_MODE: int = RESET_ZERO

    @classmethod
    def from_real(cls, W=16, F=8, beta=0.9, threshold=1.0,
                  leak_mode=LEAK_MULTIPLY, DB=8, reset_mode=RESET_ZERO):
        """Build parameters from real-valued beta and threshold.

        In shift mode, K is chosen so that 1 - 2**-K is closest to beta.
        """
        decay_q = min((1 << DB) - 1, max(0, int(round(beta * (1 << DB)))))
        k = max(1, int(round(-math.log2(max(1e-9, 1.0 - beta)))))
        return cls(W=W, F=F, LEAK_MODE=leak_mode, DB=DB, DECAY_Q=decay_q,
                   SHIFT_K=k, THRESH_Q=to_fixed(threshold, F, W),
                   RESET_MODE=reset_mode)

    @property
    def beta(self) -> float:
        """Effective (quantized) decay factor."""
        if self.LEAK_MODE == LEAK_MULTIPLY:
            return self.DECAY_Q / (1 << self.DB)
        return 1.0 - 2.0 ** -self.SHIFT_K

    def verilog_params(self) -> dict:
        return asdict(self)


def leak(v: int, p: LIFParams) -> int:
    if p.LEAK_MODE == LEAK_MULTIPLY:
        return (v * p.DECAY_Q) >> p.DB
    return v - (v >> p.SHIFT_K)


def lif_step(v: int, i_in: int, p: LIFParams) -> tuple[int, int]:
    """One fixed-point LIF update. Returns (v_next, spike)."""
    v_int = sat(leak(v, p) + i_in, p.W)
    if v_int >= p.THRESH_Q:
        v_next = 0 if p.RESET_MODE == RESET_ZERO else v_int - p.THRESH_Q
        return v_next, 1
    return v_int, 0


def lif_step_float(v: float, i_in: float, beta: float, threshold: float,
                   reset_mode: int = RESET_ZERO) -> tuple[float, int]:
    """Floating-point reference with the same update order."""
    v_int = beta * v + i_in
    if v_int >= threshold:
        return (0.0 if reset_mode == RESET_ZERO else v_int - threshold), 1
    return v_int, 0
