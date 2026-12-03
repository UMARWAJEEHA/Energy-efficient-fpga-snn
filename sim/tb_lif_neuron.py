"""cocotb testbench: lif_neuron RTL vs. the Python golden model, bit for bit."""

import json
import os
import random
import sys

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, ReadOnly

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from snnfx import LIFParams, lif_step, to_twos  # noqa: E402


def stimulus(p: LIFParams, n: int, seed: int):
    """Mostly sub-threshold drive that makes the neuron fire, plus negative
    inputs and full-scale values to exercise saturation at both ends."""
    rng = random.Random(seed)
    hi, lo = (1 << (p.W - 1)) - 1, -(1 << (p.W - 1))
    for t in range(n):
        r = rng.random()
        if r < 0.70:
            yield rng.randint(0, max(1, p.THRESH_Q // 3))
        elif r < 0.85:
            yield rng.randint(-p.THRESH_Q, 0)
        elif r < 0.93:
            yield hi
        else:
            yield lo


@cocotb.test()
async def neuron_matches_model(dut):
    p = LIFParams(**json.loads(os.environ["LIF_PARAMS"]))
    n = int(os.environ.get("N_STEPS", "2000"))

    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.rst.value = 1
    dut.en.value = 0
    dut.i_in.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0

    v_model, spikes, sat_hi, sat_lo = 0, 0, 0, 0
    hi, lo = (1 << (p.W - 1)) - 1, -(1 << (p.W - 1))
    for t, x in enumerate(stimulus(p, n, seed=p.W * 7 + p.LEAK_MODE)):
        await FallingEdge(dut.clk)
        dut.en.value = 1
        dut.i_in.value = to_twos(x, p.W)
        await RisingEdge(dut.clk)
        await ReadOnly()

        pre = v_model
        v_model, s_model = lif_step(v_model, x, p)
        v_rtl = dut.v.value.signed_integer
        s_rtl = int(dut.spike.value)
        assert (v_rtl, s_rtl) == (v_model, s_model), (
            f"step {t}: v_prev={pre} i_in={x} -> RTL (v={v_rtl}, spike={s_rtl}) "
            f"!= model (v={v_model}, spike={s_model}) with {p}")
        spikes += s_model
        sat_hi += (pre + x) >= hi
        sat_lo += (pre + x) <= lo

    dut._log.info(f"{n} steps bit-exact | spikes={spikes} | "
                  f"near +sat={sat_hi} -sat={sat_lo} | beta={p.beta:.4f}")
    assert spikes > 0
