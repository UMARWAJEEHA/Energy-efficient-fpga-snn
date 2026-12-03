"""Builds the RTL with Icarus Verilog and runs the cocotb testbenches across
several hardware configurations.  Run:  python -m pytest sim -v
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from cocotb.runner import get_runner

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from snnfx import LIFParams, FixedLayer  # noqa: E402

SIM = os.environ.get("SIM", "icarus")
RTL = [ROOT / "rtl" / "lif_core.sv"]

# (name, LIFParams) covering both leak modes, both reset modes, several widths
NEURON_CONFIGS = [
    ("w16_mul_zero", LIFParams.from_real(W=16, F=8, beta=0.9, leak_mode=0, reset_mode=0)),
    ("w16_shift_sub", LIFParams.from_real(W=16, F=8, beta=0.875, leak_mode=1, reset_mode=1)),
    ("w12_mul_sub", LIFParams.from_real(W=12, F=6, beta=0.95, leak_mode=0, reset_mode=1)),
    ("w8_shift_zero", LIFParams.from_real(W=8, F=4, beta=0.75, leak_mode=1, reset_mode=0)),
    ("w6_mul_zero", LIFParams.from_real(W=6, F=3, beta=0.8, DB=4, leak_mode=0, reset_mode=0)),
]

LAYER_CONFIGS = [
    # name, N_IN, N_OUT, WW, params
    ("16x8_w16_ww8_mul", 16, 8, 8, LIFParams.from_real(W=16, F=8, beta=0.9)),
    ("24x6_w10_ww4_shift_sub", 24, 6, 4,
     LIFParams.from_real(W=10, F=4, beta=0.875, leak_mode=1, reset_mode=1)),
    ("5x3_w8_ww6_mul", 5, 3, 6, LIFParams.from_real(W=8, F=4, beta=0.8)),
]


def _build(name, top, sources, params):
    runner = get_runner(SIM)
    build_dir = ROOT / "sim_build" / name
    runner.build(sources=sources, hdl_toplevel=top, parameters=params,
                 build_dir=build_dir, always=True,
                 build_args=["-g2012"], timescale=("1ns", "1ps"))
    return runner, build_dir


@pytest.mark.parametrize("name,p", NEURON_CONFIGS, ids=[c[0] for c in NEURON_CONFIGS])
def test_neuron(name, p):
    params = p.verilog_params()
    runner, bdir = _build(f"neuron_{name}", "lif_neuron",
                          RTL + [ROOT / "rtl" / "lif_neuron.sv"], params)
    runner.test(hdl_toplevel="lif_neuron", test_module="tb_lif_neuron",
                build_dir=bdir, test_dir=ROOT / "sim",
                extra_env={"LIF_PARAMS": json.dumps(params), "N_STEPS": "2000",
                           "PYTHONPATH": str(ROOT / "sim")})


@pytest.mark.parametrize("name,n_in,n_out,ww,p", LAYER_CONFIGS,
                         ids=[c[0] for c in LAYER_CONFIGS])
def test_layer(name, n_in, n_out, ww, p):
    rng = np.random.default_rng(n_in * 31 + n_out)
    lo, hi = -(1 << (ww - 1)), (1 << (ww - 1)) - 1
    # positively biased so the layer actually fires; still has inhibitory weights
    w = np.clip(np.round(rng.normal(0.35 * hi, 0.6 * hi, size=(n_out, n_in))),
                lo, hi).astype(np.int64)
    bdir = ROOT / "sim_build" / f"layer_{name}"
    bdir.mkdir(parents=True, exist_ok=True)
    hexfile = bdir / "weights.hex"
    FixedLayer(w, p, WW=ww).write_hex(str(hexfile))

    params = p.verilog_params()
    params.update(N_IN=n_in, N_OUT=n_out, WW=ww, WEIGHT_FILE=f'"{hexfile}"')
    runner, bdir = _build(f"layer_{name}", "lif_layer",
                          RTL + [ROOT / "rtl" / "lif_layer.sv"], params)
    cfg = {"lif": p.verilog_params(), "WW": ww, "weights": w.tolist(),
           "steps": 60, "rate": 0.3, "seed": 7}
    runner.test(hdl_toplevel="lif_layer", test_module="tb_lif_layer",
                build_dir=bdir, test_dir=ROOT / "sim",
                extra_env={"LAYER_CFG": json.dumps(cfg),
                           "PYTHONPATH": str(ROOT / "sim")})
