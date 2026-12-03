"""snnfx: bit-accurate fixed-point spiking neuron models for FPGA research."""

from .fixed import (LIFParams, lif_step, lif_step_float, sat, to_fixed,
                    from_fixed, to_twos, LEAK_MULTIPLY, LEAK_SHIFT,
                    RESET_ZERO, RESET_SUBTRACT)
from .layer import FixedLayer, FloatLayer, quantize_weights, acc_width

__all__ = ["LIFParams", "lif_step", "lif_step_float", "sat", "to_fixed",
           "from_fixed", "to_twos", "LEAK_MULTIPLY", "LEAK_SHIFT",
           "RESET_ZERO", "RESET_SUBTRACT", "FixedLayer", "FloatLayer",
           "quantize_weights", "acc_width"]
