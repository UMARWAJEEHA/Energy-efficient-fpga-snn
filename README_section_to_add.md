## Hardware and Verification

This repository contains a bit-accurate fixed-point Python model of Leaky Integrate-and-Fire (LIF) neurons and matching **SystemVerilog hardware**, with **cocotb** testbenches that check the two agree on every time step.

| Path | Contents |
| --- | --- |
| `python/snnfx/` | Bit-accurate fixed-point LIF neuron and layer models, plus a floating-point reference |
| `rtl/lif_core.sv` | LIF update: multiply or bit-shift leak, saturating integration, zero or subtract reset |
| `rtl/lif_neuron.sv` | Single registered neuron, one time step per clock |
| `rtl/lif_layer.sv` | Fully connected layer: one shared core, weights and membranes in on-chip RAM, synaptic-operation counter |
| `sim/` | cocotb testbenches comparing the hardware with the Python model at every step |
| `tests/` | Unit tests for the Python model |
| `scripts/precision_sweep.py` | Behavior at decreasing bit widths |
| `software/` | My first Python experiments (float, 8-bit and 6-bit LIF) |

### Run it

```bash
pip install -r requirements.txt     # cocotb, numpy, pytest, matplotlib
sudo apt install iverilog           # Icarus Verilog simulator

python -m pytest tests -q           # Python model tests
python -m pytest sim -q             # hardware vs model, bit for bit
python scripts/precision_sweep.py   # writes results/precision_sweep.csv and .png
```

The same tests run automatically on every push (see the **Actions** tab).

### Verified so far

All eight hardware configurations match the Python model on every time step (Icarus Verilog 12, cocotb 1.9.2).

| Configuration | Steps | Result |
| --- | --- | --- |
| Neuron, 16-bit, multiply leak, reset to zero | 2,000 | bit-exact |
| Neuron, 16-bit, shift leak, subtract reset | 2,000 | bit-exact |
| Neuron, 12-bit, multiply leak, subtract reset | 2,000 | bit-exact |
| Neuron, 8-bit, shift leak, reset to zero | 2,000 | bit-exact |
| Neuron, 6-bit, multiply leak, reset to zero | 2,000 | bit-exact |
| Layer 16×8, 8-bit weights, multiply leak | 60 | bit-exact |
| Layer 24×6, 4-bit weights, shift leak, subtract reset | 60 | bit-exact |
| Layer 5×3, 6-bit weights, multiply leak | 60 | bit-exact |

### Precision sweep

A random 64×16 layer on Poisson input, compared with floating point as the weight width drops:

![Precision sweep](results/precision_sweep.png)

Behavior stays close to floating point down to about 8 bits. **This is a behavioral check on random weights, not task accuracy.** Next: train a network, synthesize on an Artix-7 FPGA, and measure resources and power.

*Initial code developed with AI assistance; I have run, verified and studied it, and extensions and analysis are my own.*
