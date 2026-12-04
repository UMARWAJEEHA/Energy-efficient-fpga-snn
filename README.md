# Energy-Efficient FPGA SNN

[![Tests](https://github.com/UMARWAJEEHA/Energy-efficient-fpga-snn/actions/workflows/tests.yml/badge.svg)](https://github.com/UMARWAJEEHA/Energy-efficient-fpga-snn/actions/workflows/tests.yml)

**How much arithmetic precision does spiking neural network (SNN) hardware really need?**
This project builds Leaky Integrate-and-Fire (LIF) neuron hardware in SystemVerilog, verifies it bit-for-bit against a fixed-point Python model, and measures how behavior and FPGA cost change as precision is reduced.

## Research question

> How can an SNN inference architecture be implemented and optimized on an FPGA to reduce hardware resources and energy while keeping acceptable accuracy?

## What is built so far

| Path | Contents |
| --- | --- |
| `rtl/lif_core.sv` | LIF update: **multiply or bit-shift leak**, saturating integration, reset to zero or subtract reset |
| `rtl/lif_neuron.sv` | Single registered neuron, one time step per clock |
| `rtl/lif_layer.sv` | Fully connected layer: one shared core, weights and membrane potentials in on-chip RAM, synaptic-operation counter |
| `python/snnfx/` | Bit-accurate fixed-point LIF neuron and layer models, plus a floating-point reference |
| `sim/` | cocotb testbenches comparing the hardware with the Python model at every time step |
| `tests/` | Unit tests for the Python model |
| `scripts/precision_sweep.py` | Behavior at decreasing bit widths |
| `software/` | My first Python experiments (float, 8-bit and 6-bit LIF) |

## Results

### 1. Hardware matches the model bit-for-bit

All eight hardware configurations match the Python model on every time step (Icarus Verilog 12, cocotb 1.9.2). The tests run automatically on every push (see the **Actions** tab).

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

### 2. Precision sweep

A random 64×16 layer on Poisson input, compared with floating point as the weight width drops:

![Precision sweep](results/precision_sweep.png)

Behavior stays close to floating point down to about 8 bits. **This is a behavioral check on random weights, not task accuracy.**

### 3. FPGA cost of the leak: multiply vs. shift

Estimated resources for one `lif_neuron` (Yosys `synth_xilinx`, Xilinx 7-series):

| Leak | Width | LUTs | Flip-flops | CARRY4 | DSP48 |
| --- | --- | --- | --- | --- | --- |
| multiply | 16-bit | 48 | 17 | 8 | **1** |
| shift | 16-bit | 63 | 17 | 12 | **0** |
| multiply | 8-bit | 17 | 9 | 3 | **1** |
| shift | 8-bit | 24 | 9 | 5 | **0** |

The shift leak removes the DSP multiplier for about 7–15 extra LUTs. This matters when many neurons share a device with a limited number of DSP blocks. The precision sweep above shows the shift leak has a slightly larger firing-rate error at low bit widths. So the choice is a trade-off between resources and accuracy.

> These are synthesis estimates from Yosys, not Vivado place-and-route results. Vivado utilization, Fmax and power on an Artix-7 board are next.

## Run it

```bash
pip install -r requirements.txt     # cocotb, numpy, pytest, matplotlib
sudo apt install iverilog           # Icarus Verilog simulator

python -m pytest tests -q           # Python model tests
python -m pytest sim -q             # hardware vs model, bit for bit
python scripts/precision_sweep.py   # writes results/precision_sweep.csv and .png

# Optional: resource estimate (shift leak, 16-bit)
yosys -p "read_verilog -sv rtl/lif_core.sv rtl/lif_neuron.sv; chparam -set LEAK_MODE 1 lif_neuron; synth_xilinx -top lif_neuron -family xc7; stat"
```

## Interactive demo and notebook

- **[Neuromorphic computing demo on Hugging Face](https://huggingface.co/spaces/WajeehaUmar/neuromorphic-computing-demo)**: LIF membrane potential, threshold and spikes
- **Latest experiment in Google Colab:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Xx3oAqmrKCSxx3b0bEtgpO0kD45sqJa8)

## Research pipeline

```mermaid
flowchart LR
    A["Input Data"] --> B["Spike Encoding"]
    B --> C["Spiking Neural Network"]
    C --> D["LIF Neuron Processing"]
    D --> E["Spike-Based Inference"]
    E --> F["FPGA Hardware Architecture"]
    F --> G["Resource / Latency / Accuracy / Energy Analysis"]
    H["Hardware–Software Co-Design"] -.-> C
    H -.-> F
```

## Next steps

- [ ] Train a small SNN (e.g. on MNIST) and measure **task accuracy** vs. bit width, not only behavioral agreement
- [ ] Synthesize on an Artix-7 FPGA in Vivado: utilization, Fmax, power, **energy per inference**
- [ ] Compare with published FPGA SNN accelerators

## Related work

My research question builds on work showing that energy at the edge depends on **how much data is processed and at what precision**.

- **Analog-to-feature extraction at the sensor.** Lee et al. (IEEE TCASAI, 2025) present AIDEAL, an in-sensor platform that extracts task-relevant features from analog signals with analog compute-in-memory, so less data has to be digitized and transmitted. Their energy-aware quantization (HEQA) treats precision as an energy decision. My work studies the same trade-off in the digital stage that follows: how far fixed-point precision can be reduced on FPGA hardware before accuracy drops. [My paper notes](https://github.com/UMARWAJEEHA/Neuromorphic-notes/blob/main/papers/Lee2025_AIDEAL_analog-to-feature.md)
- More paper reviews: [Neuromorphic-notes](https://github.com/UMARWAJEEHA/Neuromorphic-notes)

## Researcher

**Wajeeha Umar**, M.E. Microsystem Design · Prospective ECE PhD student (Fall 2027)
[GitHub](https://github.com/UMARWAJEEHA) · [ORCID](https://orcid.org/0009-0009-1723-5723) · [LinkedIn](https://www.linkedin.com/in/wajeeha-umar-76146440/) · [Hugging Face](https://huggingface.co/WajeehaUmar)

*Initial code developed with AI assistance; I have run, verified and studied it, and extensions and analysis are my own.*
