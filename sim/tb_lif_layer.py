"""cocotb testbench: lif_layer RTL vs. FixedLayer model, bit for bit."""

import json
import os
import sys

import numpy as np

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, ReadOnly

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from snnfx import LIFParams, FixedLayer  # noqa: E402


@cocotb.test()
async def layer_matches_model(dut):
    cfg = json.loads(os.environ["LAYER_CFG"])
    p = LIFParams(**cfg["lif"])
    w = np.array(cfg["weights"], dtype=np.int64)
    model = FixedLayer(w, p, WW=cfg["WW"])
    n_in, n_out = model.n_in, model.n_out
    rng = np.random.default_rng(cfg["seed"])

    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.rst.value = 1
    dut.start.value = 0
    dut.in_spikes.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0

    total_out, latencies = 0, []
    for t in range(cfg["steps"]):
        rate = cfg["rate"] if t % 10 else 0.0          # some silent steps too
        s_in = rng.random(n_in) < rate
        word = sum(1 << i for i in range(n_in) if s_in[i])

        await FallingEdge(dut.clk)
        dut.in_spikes.value = word
        dut.start.value = 1
        await FallingEdge(dut.clk)
        dut.start.value = 0

        cycles = 1
        while True:
            await RisingEdge(dut.clk)
            await ReadOnly()
            cycles += 1
            if int(dut.done.value):
                break
            assert cycles < 10 * n_out * (n_in + 2), "layer never finished"
        latencies.append(cycles)

        expect = model.step(s_in)
        got_word = int(dut.out_spikes.value)
        got = [(got_word >> j) & 1 for j in range(n_out)]
        assert got == list(expect), (
            f"step {t}: RTL spikes {got} != model {list(expect)}")
        assert int(dut.sop_count.value) == model.sop_count, (
            f"step {t}: sop_count RTL {int(dut.sop_count.value)} "
            f"!= model {model.sop_count}")
        total_out += int(expect.sum())

    dut._log.info(
        f"{cfg['steps']} steps bit-exact | {n_in}x{n_out} | out spikes={total_out} "
        f"| SOPs={model.sop_count} | latency={latencies[0]} cycles/step")
    assert total_out > 0
    assert len(set(latencies)) == 1
