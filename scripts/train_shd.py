"""Train plain LIF and dendritic (DH-LIF) spiking networks on Spiking Heidelberg Digits.

Two neuron types, same number of synapses, same training:

  --branches 0   plain LIF (the baseline)
                   u[t] = beta * u[t-1] + sum_j w_j x_j[t]

  --branches B   multiplierless dendritic LIF, after DH-LIF (Zheng et al.,
                 Nature Communications 2024). Every synapse of a neuron is wired
                 to exactly one of its B dendritic branches (fixed random mask),
                 so the synapse count is identical to plain LIF. Each branch is a
                 shift-only low-pass filter with its own time constant:
                   i_d[t] = i_d[t-1] + ((I_d[t] - i_d[t-1]) >> k_d)
                          = (1 - 2^-k_d) * i_d[t-1] + 2^-k_d * I_d[t]
                   u[t]   = beta * u[t-1] + sum_d i_d[t]
                 Small k = fast branch, large k = slow branch (long memory).
                 In hardware a branch costs one subtract, one shift, one add and
                 one register: no multiplier.

All leaks are beta = 1 - 2^-K, the shift leak already in rtl/lif_core.sv.

Usage
-----
    pip install -r requirements-train.txt
    python scripts/train_shd.py                                  # plain LIF baseline
    python scripts/train_shd.py --recurrent                      # recurrent baseline
    python scripts/train_shd.py --branches 4 --branch-k 1,3,5,7  # dendritic
    python scripts/train_shd.py --smoke --branches 4             # 1-minute pipeline test

The first real run downloads SHD (~0.5 GB) into ./data/shd. Use a GPU
(e.g. free Google Colab): a run takes roughly 10-30 minutes there.

Outputs (in results/):
    shd_<tag>.json   settings, per-epoch loss/accuracy, firing rate
    shd_<tag>.pt     trained weights, branch mask (float; quantization comes later)
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


# ----------------------------------------------------------------- data

def binarize(frames):
    """(T, 1, 700) event counts -> (T, 700) float 0/1 spikes."""
    x = torch.as_tensor(np.asarray(frames), dtype=torch.float32)
    return (x.reshape(x.shape[0], -1) > 0).float()


class ShdFrames(torch.utils.data.Dataset):
    """SHD binned into n_time_bins frames, cached to disk after the first pass."""

    def __init__(self, root, train, n_bins):
        import tonic
        tf = tonic.transforms.ToFrame(sensor_size=tonic.datasets.SHD.sensor_size,
                                      n_time_bins=n_bins)
        base = tonic.datasets.SHD(save_to=root, train=train, transform=tf)
        cache = os.path.join(root, f"cache_{'train' if train else 'test'}_T{n_bins}")
        self.ds = tonic.DiskCachedDataset(base, cache_path=cache)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        frames, label = self.ds[i]
        return binarize(frames), int(label)


class RandomFrames(torch.utils.data.Dataset):
    """Random spikes with a learnable class pattern, for --smoke runs only."""

    def __init__(self, n, n_bins, n_in=700, n_cls=20, seed=0):
        # class patterns are shared by train and test; only the samples differ
        proto = (torch.rand(n_cls, n_in, generator=torch.Generator().manual_seed(0))
                 < 0.05).float()
        g = torch.Generator().manual_seed(seed)
        self.y = torch.randint(0, n_cls, (n,), generator=g)
        noise = (torch.rand(n, n_bins, n_in, generator=g) < 0.01).float()
        self.x = torch.clamp(noise + proto[self.y][:, None, :]
                             * (torch.rand(n, n_bins, 1, generator=g) < 0.3), 0, 1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], int(self.y[i])


# ---------------------------------------------------------------- model

def branch_mask(n_branches, n_post, n_pre, seed):
    """(B, n_post, n_pre) 0/1 mask: each synapse belongs to exactly one branch."""
    g = torch.Generator().manual_seed(seed)
    which = torch.randint(0, n_branches, (n_post, n_pre), generator=g)
    return torch.stack([(which == d).float() for d in range(n_branches)])


class SnnNet(nn.Module):
    """700 -> H hidden (plain or dendritic LIF, optionally recurrent) -> 20 leaky readout."""

    def __init__(self, n_in=700, n_hidden=128, n_out=20, k_hidden=5, k_out=4,
                 recurrent=False, branch_k=(), mask_seed=1234):
        super().__init__()
        self.n_hidden = n_hidden
        self.beta_out = 1.0 - 2.0 ** -k_out
        self.fc_in = nn.Linear(n_in, n_hidden, bias=False)
        self.fc_rec = nn.Linear(n_hidden, n_hidden, bias=False) if recurrent else None
        self.lif = snn.Leaky(beta=1.0 - 2.0 ** -k_hidden, threshold=1.0,
                             reset_mechanism="zero",
                             spike_grad=surrogate.fast_sigmoid(slope=25))
        self.fc_out = nn.Linear(n_hidden, n_out, bias=False)

        self.n_branches = len(branch_k)
        if self.n_branches:
            # gain 2^-k of each branch filter, shape (B, 1, 1) for broadcasting
            self.register_buffer("branch_gain",
                                 torch.tensor([2.0 ** -k for k in branch_k]).view(-1, 1, 1))
            self.register_buffer("mask_in", branch_mask(self.n_branches, n_hidden, n_in,
                                                        mask_seed))
            if recurrent:
                self.register_buffer("mask_rec", branch_mask(self.n_branches, n_hidden,
                                                             n_hidden, mask_seed + 1))
            # the filters scale input by 2^-k, so start branch weights larger
            with torch.no_grad():
                self.fc_in.weight.mul_(float(np.sqrt(self.n_branches)))

    def _input_current(self, x_t, spk):
        """Return per-branch input (B, batch, H), or (batch, H) for plain LIF."""
        if not self.n_branches:
            cur = self.fc_in(x_t)
            if self.fc_rec is not None:
                cur = cur + self.fc_rec(spk)
            return cur
        w = self.fc_in.weight.unsqueeze(0) * self.mask_in            # (B, H, n_in)
        cur = torch.einsum("bi,dhi->dbh", x_t, w)
        if self.fc_rec is not None:
            wr = self.fc_rec.weight.unsqueeze(0) * self.mask_rec
            cur = cur + torch.einsum("bi,dhi->dbh", spk, wr)
        return cur

    def forward(self, x):
        """x: (batch, T, n_in) -> readout membrane (T, batch, n_out), hidden spikes."""
        b, T, _ = x.shape
        dev = x.device
        mem_h = self.lif.init_leaky()
        spk = torch.zeros(b, self.n_hidden, device=dev)
        mem_o = torch.zeros(b, self.fc_out.out_features, device=dev)
        i_d = torch.zeros(self.n_branches, b, self.n_hidden, device=dev)
        outs, spks = [], []
        for t in range(T):
            cur = self._input_current(x[:, t], spk)
            if self.n_branches:
                i_d = i_d + (cur - i_d) * self.branch_gain           # shift filter per branch
                cur = i_d.sum(0)                                     # dendrites -> soma
            spk, mem_h = self.lif(cur, mem_h)
            mem_o = self.beta_out * mem_o + self.fc_out(spk)         # leaky integrator readout
            outs.append(mem_o)
            spks.append(spk)
        return torch.stack(outs), torch.stack(spks)


def logits_from(mem_out):
    return mem_out.max(dim=0).values            # max over time


def hardware_cost(n_in, n_hidden, recurrent, n_branches, n_out=20,
                  weight_bits=8, state_bits=16):
    """What the FPGA has to store: synapses, state registers and memory bits."""
    syn = n_hidden * n_in + (n_hidden * n_hidden if recurrent else 0) + n_hidden * n_out
    regs = n_hidden * (1 + n_branches) + n_out
    return dict(synapses=syn, membrane_regs=n_hidden, branch_regs=n_hidden * n_branches,
                memory_kbit=round((syn * weight_bits + regs * state_bits) / 1000, 1))


def ops_per_sample(in_spikes, hid_spikes, T, n_hidden, n_branches, recurrent, n_out=20):
    """Add/subtract operations per sample, the main driver of FPGA energy.

    Spikes are averaged per sample from the test set. Synaptic ops are event-driven
    (one weight add per spike per target neuron), identical for plain and dendritic
    LIF because every synapse lands on exactly one branch. State ops happen every
    time step whether or not spikes arrive:
        soma      shift-leak subtract + threshold compare      2 per neuron per step
        branch    (I - i) subtract + add (shift is wiring)     2 per branch per step
        dendrite  summing B branches into the soma             B-1 per neuron per step
        readout   shift-leak subtract                          1 per output per step
    """
    syn = in_spikes * n_hidden + hid_spikes * n_out
    if recurrent:
        syn += hid_spikes * n_hidden
    state = T * (2 * n_hidden + n_out)
    if n_branches:
        state += T * n_hidden * (2 * n_branches + n_branches - 1)
    return dict(synaptic_ops=round(syn), state_ops=round(state),
                total_ops=round(syn + state))


# ------------------------------------------------------------- training

def run_epoch(model, loader, device, opt=None):
    train = opt is not None
    model.train(train)
    loss_fn = nn.CrossEntropyLoss()
    tot_loss, correct, n, rate_sum = 0.0, 0, 0, 0.0
    run_epoch.in_spikes = run_epoch.hid_spikes = 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            mem_out, spk = model(x)
            run_epoch.in_spikes += x.sum().item()
            run_epoch.hid_spikes += spk.sum().item()
            logits = logits_from(mem_out)
            loss = loss_fn(logits, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            rate_sum += spk.mean().item() * len(y)
            n += len(y)
    return tot_loss / n, correct / n, rate_sum / n


def parse_k_list(s):
    return tuple(int(v) for v in s.split(",")) if s else ()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/shd")
    p.add_argument("--bins", type=int, default=100, help="time steps per sample")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--k-hidden", type=int, default=5, help="soma leak: beta = 1 - 2^-K")
    p.add_argument("--k-out", type=int, default=4, help="readout leak: beta = 1 - 2^-K")
    p.add_argument("--recurrent", action="store_true")
    p.add_argument("--branches", type=int, default=0,
                   help="dendritic branches per neuron (0 = plain LIF)")
    p.add_argument("--branch-k", default="",
                   help="comma list of branch shifts, one per branch, e.g. 1,3,5,7 "
                        "(default: evenly spread from 1 to 7)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--smoke", action="store_true", help="random data, 2 epochs")
    p.add_argument("--out", default="results")
    a = p.parse_args()

    branch_k = parse_k_list(a.branch_k)
    if a.branches and not branch_k:
        branch_k = tuple(int(round(v)) for v in np.linspace(1, 7, a.branches))
    if a.branches and len(branch_k) != a.branches:
        p.error(f"--branch-k needs {a.branches} values, got {len(branch_k)}")
    if not a.branches:
        branch_k = ()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if a.smoke:
        a.epochs = min(a.epochs, 2)
        train_ds = RandomFrames(512, a.bins, seed=1)
        test_ds = RandomFrames(256, a.bins, seed=2)
    else:
        train_ds = ShdFrames(a.data, True, a.bins)
        test_ds = ShdFrames(a.data, False, a.bins)

    kw = dict(batch_size=a.batch, num_workers=0 if a.smoke else a.workers)
    train_dl = torch.utils.data.DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    test_dl = torch.utils.data.DataLoader(test_ds, shuffle=False, **kw)

    model = SnnNet(n_hidden=a.hidden, k_hidden=a.k_hidden, k_out=a.k_out,
                   recurrent=a.recurrent, branch_k=branch_k,
                   mask_seed=1234 + a.seed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    kind = f"dh{a.branches}_k{'-'.join(map(str, branch_k))}" if a.branches else "lif"
    tag = ("smoke_" if a.smoke else "") + ("rec_" if a.recurrent else "ff_") \
        + f"{kind}_H{a.hidden}_K{a.k_hidden}_s{a.seed}"
    cost = hardware_cost(700, a.hidden, a.recurrent, a.branches)
    print(f"device={device}  train={len(train_ds)}  test={len(test_ds)}  tag={tag}")
    print(f"hardware: {cost}")

    history, best = [], 0.0
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, _ = run_epoch(model, train_dl, device, opt)
        te_loss, te_acc, rate = run_epoch(model, test_dl, device)
        sched.step()
        best = max(best, te_acc)
        history.append(dict(epoch=ep, train_loss=tr_loss, train_acc=tr_acc,
                            test_loss=te_loss, test_acc=te_acc, hidden_rate=rate))
        print(f"ep {ep:3d}  train {tr_acc:6.2%}  test {te_acc:6.2%}  "
              f"rate {rate:.3f}  ({time.time() - t0:.0f}s)")

    # operation count from the final test pass (spikes averaged per sample)
    n_test = len(test_ds)
    ops = ops_per_sample(run_epoch.in_spikes / n_test, run_epoch.hid_spikes / n_test,
                         a.bins, a.hidden, a.branches, a.recurrent)
    print(f"ops per sample: {ops}")

    os.makedirs(a.out, exist_ok=True)
    summary = dict(settings=vars(a), branch_k=list(branch_k), device=device,
                   beta_hidden=1 - 2 ** -a.k_hidden, hardware=cost, ops=ops,
                   final_test_acc=history[-1]["test_acc"], best_test_acc=best,
                   history=history)
    with open(os.path.join(a.out, f"shd_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    torch.save(model.state_dict(), os.path.join(a.out, f"shd_{tag}.pt"))
    print(f"final test accuracy {history[-1]['test_acc']:.2%}  (best {best:.2%})")


if __name__ == "__main__":
    main()
