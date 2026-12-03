"""Precision sweep: how much does fixed-point bit width change SNN behaviour?

A first experiment for the research question "precision vs. energy".
A random (untrained) 64 -> 16 LIF layer is driven by Poisson spike trains.
The floating-point layer is the reference; the bit-accurate fixed-point
model (identical to the RTL) is run at decreasing precision with both the
multiply leak and the multiplier-free shift leak.

Precision knob b:  weights WW = b bits, F = b - 1 fractional bits,
membrane W = b + 3 bits (sign + headroom above the 1.0 threshold).

Metrics per configuration (averaged over trials):
  rate_err   mean |rate_fixed - rate_float| / mean rate_float
  spike_f1   F1 of output spikes coinciding in the same time step
  mem_bits   on-chip memory: N_OUT*N_IN*WW + N_OUT*W

These are behavioural proxies on random weights. They are NOT accuracy on
a task: the next step is to repeat this with a trained network
(snnTorch / Norse) on N-MNIST or SHD and report classification accuracy.

Usage:  python scripts/precision_sweep.py [--out results]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from snnfx import (LIFParams, FixedLayer, FloatLayer, quantize_weights,  # noqa: E402
                   LEAK_MULTIPLY, LEAK_SHIFT)

N_IN, N_OUT, STEPS, RATE, TRIALS = 64, 16, 400, 0.15, 5
BETA, THRESH = 0.875, 1.0          # 0.875 = 1 - 2^-3, exact in shift mode
BITS = [12, 10, 8, 7, 6, 5, 4, 3]


def run(layer, spikes):
    layer.reset()
    return np.stack([layer.step(s) for s in spikes])


def f1(a, b):
    tp = np.logical_and(a, b).sum()
    denom = a.sum() + b.sum()
    return 1.0 if denom == 0 else 2 * tp / denom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for leak_mode, leak_name in [(LEAK_MULTIPLY, "multiply"), (LEAK_SHIFT, "shift")]:
        for b in BITS:
            errs, f1s = [], []
            for trial in range(TRIALS):
                rng = np.random.default_rng(1000 + trial)
                wf = rng.normal(0.06, 0.12, size=(N_OUT, N_IN)).clip(-0.99, 0.99)
                spikes = rng.random((STEPS, N_IN)) < RATE

                ref = run(FloatLayer(wf, beta=BETA, threshold=THRESH), spikes)

                W, F, WW = b + 3, b - 1, b
                p = LIFParams.from_real(W=W, F=F, beta=BETA, threshold=THRESH,
                                        leak_mode=leak_mode, DB=max(4, b))
                fx = run(FixedLayer(quantize_weights(wf, F, WW), p, WW=WW), spikes)

                r_ref, r_fx = ref.mean(0), fx.mean(0)
                errs.append(np.abs(r_fx - r_ref).mean() / max(1e-9, r_ref.mean()))
                f1s.append(f1(fx.astype(bool), ref.astype(bool)))

            rows.append({
                "leak": leak_name, "bits": b, "W": b + 3, "F": b - 1, "WW": b,
                "beta_q": round(p.beta, 4),
                "rate_err": round(float(np.mean(errs)), 4),
                "spike_f1": round(float(np.mean(f1s)), 4),
                "mem_bits": N_OUT * N_IN * b + N_OUT * (b + 3),
            })
            r = rows[-1]
            print(f"{leak_name:8s} b={b:2d}  W={r['W']:2d} F={r['F']:2d}  "
                  f"beta={r['beta_q']:.4f}  rate_err={r['rate_err']:.3f}  "
                  f"spike_F1={r['spike_f1']:.3f}  mem={r['mem_bits']} bits")

    csv_path = os.path.join(args.out, "precision_sweep.csv")
    with open(csv_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {csv_path}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot")
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for leak_name, style in [("multiply", "o-"), ("shift", "s--")]:
        sub = [r for r in rows if r["leak"] == leak_name]
        x = [r["bits"] for r in sub]
        axes[0].plot(x, [r["spike_f1"] for r in sub], style, label=f"{leak_name} leak")
        axes[1].plot(x, [100 * r["rate_err"] for r in sub], style, label=f"{leak_name} leak")
    axes[0].set(xlabel="weight bits b  (W = b+3, F = b-1)", ylabel="spike F1 vs float",
                ylim=(0, 1.02), title="Spike-train agreement")
    axes[1].set(xlabel="weight bits b  (W = b+3, F = b-1)", ylabel="firing-rate error (%)",
                title="Firing-rate error vs float")
    for ax in axes:
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"Random {N_IN}x{N_OUT} LIF layer, Poisson input p={RATE}, "
                 f"{STEPS} steps, {TRIALS} trials (behavioural proxy, not task accuracy)",
                 fontsize=9)
    fig.tight_layout()
    png = os.path.join(args.out, "precision_sweep.png")
    fig.savefig(png, dpi=150)
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
