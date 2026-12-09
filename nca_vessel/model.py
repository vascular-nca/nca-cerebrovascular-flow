"""Neural cellular automata on a vessel domain, and the tissue compartment that feeds the veins.

State per voxel: C channels; channel 0 is the contrast attenuation (0..1), the rest are hidden. The domain is a sparse set of 0.5 mm voxels,
so the state is a flat (n, C) tensor and neighbors come from precomputed index tables.

One update step:
  perception  [own state, mean of the 6 axial neighbors at distance 1, 2 and 4 voxels, axial gradients at distance 1, static features]
  update      1 hidden ReLU layer -> delta, applied to a random half of the voxels (stochastic firing; at evaluation every voxel gets 0.5)
  gate        a voxel can take up contrast only if it, or a voxel touching it (26-neighborhood), already holds >= GATE_THR of contrast,
              so contrast travels through connected vessel voxels and never appears out of nowhere
  seed        the injection voxels are held at 1
ArteryNCA is pinned at the carotid seed. VeinNCA has no seed: contrast enters only as the tissue outflow (Tissue) added after each step.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

AX6 = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
N26 = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
GATE_THR = 0.05


def neighbor_tables(grid, domain_idx):
    """-> dict of long tensors: n6[s] (n, 6) for s in (1, 2, 4), n26 (n, 26); missing neighbors point to row n (a zero pad row)."""
    n = len(domain_idx)
    lut = np.full(grid.n, n, np.int64)
    lut[domain_idx] = np.arange(n)
    ijk = np.stack(np.unravel_index(domain_idx, grid.shape), 1)
    shape = np.array(grid.shape)

    def look(offs, s):
        cols = []
        for o in offs:
            q = ijk + s * np.array(o)
            ok = ((q >= 0) & (q < shape)).all(1)
            flat = np.where(ok, np.ravel_multi_index(tuple(np.clip(q, 0, shape - 1).T), grid.shape), 0)
            cols.append(np.where(ok, lut[flat], n))
        return torch.as_tensor(np.stack(cols, 1))
    return dict(n6={s: look(AX6, s) for s in (1, 2, 4)}, n26=look(N26, 1))


class _SpMM(torch.autograd.Function):
    """y = A @ x with a fixed sparse A and its precomputed transpose (the backward pass is another sparse product)."""
    @staticmethod
    def forward(ctx, x, A, AT):
        ctx.AT = AT
        return torch.sparse.mm(A, x)

    @staticmethod
    def backward(ctx, g):
        return torch.sparse.mm(ctx.AT, g.contiguous()), None, None


def build_operators(tabs, n, device):
    """CSR matrix P (6n x n): stacked mean of the 6 axial neighbors at distance 1, 2, 4 and the axial gradients at distance 1. -> (P, P^T)."""
    rows, cols, vals = [], [], []
    ar = torch.arange(n)
    for block, s in enumerate((1, 2, 4)):
        t = tabs["n6"][s].cpu()
        for k in range(6):
            ok = t[:, k] < n
            rows.append(block * n + ar[ok]); cols.append(t[ok, k]); vals.append(torch.full((int(ok.sum()),), 1.0 / 6))
    t = tabs["n6"][1].cpu()
    for g in range(3):
        for k, sign in ((2 * g, 1.0), (2 * g + 1, -1.0)):
            ok = t[:, k] < n
            rows.append((3 + g) * n + ar[ok]); cols.append(t[ok, k]); vals.append(torch.full((int(ok.sum()),), sign))
    r, c, v = torch.cat(rows), torch.cat(cols), torch.cat(vals)
    P = torch.sparse_coo_tensor(torch.stack([r, c]), v, (6 * n, n)).coalesce()
    PT = torch.sparse_coo_tensor(torch.stack([c, r]), v, (n, 6 * n)).coalesce()
    return P.to_sparse_csr().to(device), PT.to_sparse_csr().to(device)


def to_device(tabs, dev):
    return dict(n6={s: t.to(dev) for s, t in tabs["n6"].items()}, n26=tabs["n26"].to(dev))


class ArteryNCA(nn.Module):
    def __init__(self, n_static=2, channels=8, hidden=64, att_cap=1.0):
        super().__init__()
        self.C = channels
        self.att_cap = float(att_cap)
        self.l1 = nn.Linear(7 * channels + n_static, hidden)
        self.l2 = nn.Linear(hidden, channels)
        nn.init.zeros_(self.l2.weight); nn.init.zeros_(self.l2.bias)
        with torch.no_grad():
            self.l2.bias[0] = 0.02                       # small positive drift so contrast starts spreading from the seed

    def _step(self, state, static, fire, seed, P, PT, n26):
        n, C = state.shape
        feats = _SpMM.apply(state, P, PT).view(6, n, C)
        x = torch.cat([state, feats[0], feats[1], feats[2], feats[3], feats[4], feats[5], static], 1)
        d = self.l2(torch.relu(self.l1(x)))
        with torch.no_grad():                            # the gate is a constant for the gradient
            a_pad = torch.cat([state[:, 0], state.new_zeros(1)])
            act = a_pad[n26].max(1).values
            gate = torch.clamp(torch.maximum(act, state[:, 0]) / GATE_THR, 0, 1)
        d = torch.cat([d[:, :1] * gate[:, None], d[:, 1:]], 1)
        new = state + fire[:, None] * d
        att = torch.where(seed, torch.ones_like(new[:, 0]), torch.clamp(new[:, 0], 0.0, self.att_cap))
        return torch.cat([att[:, None], new[:, 1:]], 1)

    def _fire(self, n, static, train, fire_prob, gen):
        if train:
            return (torch.rand(n, device=static.device, generator=gen) < fire_prob).float()
        return static.new_full((n,), fire_prob)

    def rollout(self, static, seed, tabs, ops, steps, save_at, fire_prob=0.5, train=True, use_ckpt=True, gen=None):
        """Runs `steps` steps from an empty state; returns the attenuation (n,) after each step in save_at (1-based)."""
        n = static.shape[0]
        state = static.new_zeros(n, self.C)
        out = []
        for s in range(1, steps + 1):
            args = (state, static, self._fire(n, static, train, fire_prob, gen), seed, ops[0], ops[1], tabs["n26"])
            state = ckpt.checkpoint(self._step, *args, use_reentrant=False) if (train and use_ckpt) else self._step(*args)
            if s in save_at:
                out.append(state[:, 0])
        return out


class VeinNCA(ArteryNCA):
    """Same update rule; no seed. Contrast enters as source[s] = W @ parcel_out[s] / K, added after each step."""

    def rollout(self, static, W, parcel_out, K, tabs, ops, steps, save_at, fire_prob=0.5, train=True, use_ckpt=True):
        n = static.shape[0]
        state = static.new_zeros(n, self.C)
        no_seed = static.new_zeros(n, dtype=torch.bool)
        out = []
        for s in range(1, steps + 1):
            fire = (torch.rand(n, device=static.device) < fire_prob).float() if train else static.new_full((n,), fire_prob)
            args = (state, static, fire, no_seed, ops[0], ops[1], tabs["n26"])
            state = ckpt.checkpoint(self._step, *args, use_reentrant=False) if (train and use_ckpt) else self._step(*args)
            src = torch.sparse.mm(W, parcel_out[s][:, None])[:, 0] / K
            a = torch.clamp(state[:, 0] + src, 0.0, self.att_cap)
            state = torch.cat([a[:, None], state[:, 1:]], 1)
            if s in save_at:
                out.append(state[:, 0])
        return out


class Tissue(nn.Module):
    """Brain parcels between arteries and veins. Per parcel: input = weighted mean of nearby distal-artery contrast; two first-order
    tissue stages with a fitted time constant tau (in DSA frames), then two venule stages with one shared constant tv.
    Outflow q * C with q = scale * blood volume / tau. Image contribution: blood volume * tissue concentration."""

    def __init__(self, n_parcels, dev):
        super().__init__()
        p = lambda x: nn.Parameter(torch.as_tensor(x, dtype=torch.float32, device=dev))
        self.log_tau, self.log_b = p(np.full(n_parcels, np.log(1.5))), p(np.full(n_parcels, np.log(0.003)))
        self.log_tv = p(np.log(0.75))
        with torch.no_grad():
            start = float(torch.log(torch.mean(torch.exp(self.log_b) / torch.exp(self.log_tau))))
        self.log_fs = p(-start)                          # start with a mean parcel flow of 1 voxel volume per frame

    def forward(self, inp, K, record_steps):
        """inp (T+1, parcels) -> parcel outflow (T+1, parcels), tissue concentration at record_steps (len, parcels)."""
        dt = 1.0 / K
        tau = torch.exp(self.log_tau).clamp(min=0.1)
        keep, keep_v = torch.exp(-dt / tau), torch.exp(-dt / torch.exp(self.log_tv).clamp(min=0.05))
        q = torch.exp(self.log_fs + self.log_b) / tau
        s1, s2, v1, v2 = [torch.zeros_like(tau) for _ in range(4)]
        out, tis, rec = [torch.zeros_like(tau)], [], set(record_steps)
        for k in range(1, inp.shape[0]):
            s1 = keep * s1 + (1 - keep) * inp[k]
            s2 = keep * s2 + (1 - keep) * s1
            v1 = keep_v * v1 + (1 - keep_v) * s2
            v2 = keep_v * v2 + (1 - keep_v) * v1
            out.append(q * v2)
            if k in rec:
                tis.append(0.5 * (s1 + s2))
        return torch.stack(out), torch.stack(tis)
