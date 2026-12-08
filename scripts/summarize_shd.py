"""Collect results/shd_*.json into one table (printed and saved as CSV).

    python scripts/summarize_shd.py                 # reads results/
    python scripts/summarize_shd.py --dir my_runs   # another folder
"""

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results")
    a = p.parse_args()

    groups = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(a.dir, "shd_*.json"))):
        if os.path.basename(path).startswith("shd_smoke"):
            continue
        with open(path) as f:
            r = json.load(f)
        s = r["settings"]
        kind = "LIF" if not s["branches"] else \
            f"DH {s['branches']}br k={'/'.join(map(str, r['branch_k']))}"
        key = ("rec" if s["recurrent"] else "ff", kind, s["hidden"], s["k_hidden"])
        groups[key].append((r["final_test_acc"], r["best_test_acc"],
                            r["history"][-1]["hidden_rate"], r["hardware"]))

    if not groups:
        print(f"no results in {a.dir}/")
        return

    rows = []
    for (topo, kind, hidden, kh), runs in sorted(groups.items()):
        acc = np.array([x[0] for x in runs])
        hw = runs[0][3]
        rows.append(dict(topology=topo, neuron=kind, hidden=hidden, soma_K=kh,
                         seeds=len(runs), test_acc_mean=round(acc.mean() * 100, 2),
                         test_acc_std=round(acc.std() * 100, 2),
                         spike_rate=round(float(np.mean([x[2] for x in runs])), 4),
                         synapses=hw["synapses"], branch_regs=hw["branch_regs"]))

    hdr = f"{'topo':4} {'neuron':22} {'H':>4} {'seeds':>5} {'acc %':>13} " \
          f"{'rate':>6} {'synapses':>9} {'br regs':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['topology']:4} {r['neuron']:22} {r['hidden']:>4} {r['seeds']:>5} "
              f"{r['test_acc_mean']:>6.2f} ± {r['test_acc_std']:<4.2f} "
              f"{r['spike_rate']:>6.3f} {r['synapses']:>9} {r['branch_regs']:>7}")

    out = os.path.join(a.dir, "shd_summary.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
