"""Collect results/shd_*.json into one table, a CSV and the accuracy-vs-cost figure.

    python scripts/summarize_shd.py                 # reads results/
    python scripts/summarize_shd.py --dir my_runs   # another folder

Writes <dir>/shd_summary.csv and <dir>/shd_accuracy_vs_cost.png.
The figure is the key result: if the dendritic curve sits above/left of the
plain-LIF curve, dendrites give more accuracy for the same hardware cost.
"""

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np


def load_rows(folder):
    groups = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(folder, "shd_*.json"))):
        if os.path.basename(path).startswith("shd_smoke"):
            continue
        with open(path) as f:
            r = json.load(f)
        s = r["settings"]
        kind = "LIF" if not s["branches"] else \
            f"DH {s['branches']}br k={'/'.join(map(str, r['branch_k']))}"
        key = ("rec" if s["recurrent"] else "ff", kind, s["hidden"], s["k_hidden"])
        groups[key].append(r)

    rows = []
    for (topo, kind, hidden, kh), runs in sorted(groups.items(),
                                                key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        acc = np.array([r["final_test_acc"] for r in runs]) * 100
        ops = [r["ops"]["total_ops"] for r in runs if "ops" in r]
        hw = runs[0]["hardware"]
        rows.append(dict(topology=topo, neuron=kind, hidden=hidden, soma_K=kh,
                         seeds=len(runs), test_acc_mean=round(acc.mean(), 2),
                         test_acc_std=round(acc.std(), 2),
                         spike_rate=round(float(np.mean(
                             [r["history"][-1]["hidden_rate"] for r in runs])), 4),
                         synapses=hw["synapses"], branch_regs=hw["branch_regs"],
                         memory_kbit=hw.get("memory_kbit", ""),
                         kops_per_sample=round(np.mean(ops) / 1000, 1) if ops else ""))
    return rows


def print_table(rows):
    hdr = (f"{'topo':4} {'neuron':20} {'H':>4} {'seeds':>5} {'acc %':>13} "
           f"{'rate':>6} {'synapses':>9} {'mem kbit':>8} {'kops/sample':>11}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['topology']:4} {r['neuron']:20} {r['hidden']:>4} {r['seeds']:>5} "
              f"{r['test_acc_mean']:>6.2f} ± {r['test_acc_std']:<4.2f} "
              f"{r['spike_rate']:>6.3f} {r['synapses']:>9} {r['memory_kbit']!s:>8} "
              f"{r['kops_per_sample']!s:>11}")


def plot(rows, out_png):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping figure")
        return
    series = defaultdict(list)
    for r in rows:
        if r["kops_per_sample"] == "":
            continue
        series[f"{r['topology']} {r['neuron']}"].append(r)
    if not series:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, xkey, xlabel in ((axes[0], "kops_per_sample", "operations per sample (thousands)"),
                             (axes[1], "memory_kbit", "on-chip memory (kbit)")):
        for name, pts in sorted(series.items()):
            pts = sorted(pts, key=lambda r: r[xkey])
            x = [p[xkey] for p in pts]
            y = [p["test_acc_mean"] for p in pts]
            e = [p["test_acc_std"] for p in pts]
            ax.errorbar(x, y, yerr=e, marker="o", capsize=3, label=name)
            for p in pts:
                ax.annotate(f"H={p['hidden']}", (p[xkey], p["test_acc_mean"]),
                            textcoords="offset points", xytext=(4, -10), fontsize=7)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("SHD test accuracy (%)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle("Accuracy vs hardware cost (up-left is better)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"saved {out_png}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results")
    a = p.parse_args()

    rows = load_rows(a.dir)
    if not rows:
        print(f"no results in {a.dir}/")
        return
    print_table(rows)
    out = os.path.join(a.dir, "shd_summary.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {out}")
    plot(rows, os.path.join(a.dir, "shd_accuracy_vs_cost.png"))


if __name__ == "__main__":
    main()
