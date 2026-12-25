# -*- coding: utf-8 -*-
"""
Compact wavefunctions for the 2D transverse-field Ising model on a periodic L x L lattice.

H = -J sum_<ij> Z_i Z_j - h sum_i X_i

The network reads spins s(j) = +1 or -1 and returns ln psi(s). (V * f)(j) below means sliding the
kernel V over the grid f, with edges that wrap round.

    fuzzy grid    t(j)  = tanh[ (W * s)(j) ]
    order 1       f1(j) =       s(j) (A * s)(j)                              raw with raw
                          + 1/2 [ s(j) (B * t)(j) + t(j) (B * s)(j) ]        raw with fuzzy
                          +       t(j) (C * t)(j)                            fuzzy with fuzzy
    next orders   f(n+1)(j) = (V(n+1) * fn)(j) f1(j)
    correction    g(j)  = o . tanh( M [f1(j), ..., fk(j)] + b )
    output        ln psi = sum_j [ f1(j) + ... + fk(j) + g(j) ]

Two mixed grids (--grids 2) replaces this by two fuzzy grids, a = 1 and 2, that read each other's
scores at every later order. It has no raw-spin term and no site network:

    fuzzy grids   u_a(j)     = tanh[ (K_a * s)(j) ]
    order 1       f1_a(j)    = u_a(j) (V1_a * u_a)(j)
    next orders   f(n+1)_a(j) = f1_a(j) [ (V(n+1)_a1 * fn_1)(j) + (V(n+1)_a2 * fn_2)(j) ]
    output        ln psi     = sum over j, a and all orders

Switches:

    original                   --pairs A   --hidden 0
    1. fuzzy-pair chain        --pairs ABC --hidden 0       (stage 1 also needs --pairs AB)
    2. site network            --pairs A   --hidden 8
    3. combined                --pairs ABC --hidden 8       (default)
    4. two mixed grids         --grids 2

Kernels: --kernel full has one weight per symmetry-distinct distance. --kernel compact has 8 numbers
at any L: 6 weights for distances below 3 and a tail c / r^p beyond.

Everything a run produces goes to <out_dir>/<run_name>/, in the same form as resnet_jastrow_v3.py:
    checkpoint.pt      everything needed to resume; written every --save_every iterations and on
                       Ctrl-C, SIGTERM (vast.ai or docker stop) or a crash
    train_log.csv      one row per iteration: the columns of resnet_jastrow_v3.py, then the columns of
                       this architecture
    model_params.pt    plain state_dict, also written when a run is stopped early
    results.json       only here: final numbers on fresh samples with the parameters frozen

Columns that need a note:
    v_a_b              pair weight between spins at distance (a, b), v = 2 A, as in v3's spin Jastrow
    kernel_change      relative change of all kernel weights since the start of the run
                       (empty with --grids 2, which has no raw-spin pair term)
    W_even_norm, W_odd_norm, U_norm   v3's feature Jastrow; this model has none, so they stay empty
    size_*             typical (root mean square) size per site of W * s, each pair term, each order, g;
                       with --grids 2 of K_a * s and of each order in each grid (size_order2_1: grid 1)
    A_a_b, V2_a_b ...  kernel values by distance, every --diag_every iterations; with --grids 2 the
                       kernel names are K1, K2, V1_1, V1_2 and V2_12 (order 2, grid 1 reads grid 2)

Usage:
    python -u compact_chain_2d.py --check --L 4                 # tests only, no training
    # Colab, saving to Google Drive (mount it first)
    python -u compact_chain_2d.py --L 16 --k 4 --out_dir /content/drive/MyDrive/runs --run_name k4
    # two mixed grids
    python -u compact_chain_2d.py --L 16 --grids 2 --run_name grids2
    # vast.ai
    python -u compact_chain_2d.py --L 16 --k 4 --out_dir /workspace/runs --run_name k4
    python -u compact_chain_2d.py --resume /workspace/runs/k4
    # start from another run (folder, checkpoint.pt or model_params.pt); parts it lacks start fresh
    python -u compact_chain_2d.py --L 16 --k 5 --init_from runs/k4 --run_name k5_from_k4
"""

import argparse
import copy
import csv
import itertools
import json
import math
import os
import signal
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, grad, vmap

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cuda.matmul.allow_tf32 = False

CORE_RADIUS = 3         # compact kernels: free weights below this distance, a smooth tail from it on
TAIL_POWER = 1.0        # starting value of p in the tail c / r^p


# ==========================================================================
# 1. Settings (every field is also a command-line flag)
# ==========================================================================

@dataclass
class Config:
    L: int = 16
    J: float = 1.0
    h: float = 3.05
    seed: int = 0

    k: int = 4                  # number of orders
    grids: int = 2              # 2: two mixed fuzzy grids; pairs and hidden are then not used
    pairs: str = 'ABC'          # pair terms in order 1: A raw-raw, B raw-fuzzy, C fuzzy-fuzzy
    filter: int = 5             # width of the fuzzy filter W: 3 or 5
    hidden: int = 8             # hidden units of the site network; 0 switches it off
    kernel: str = 'full'        # 'full' or 'compact'
    init_noise: float = 0.01    # size of the random starting weights
    init_from: str = ''         # run folder, checkpoint.pt or model_params.pt to start from

    chains: int = 1024
    sweeps: int = 4             # sweeps between two iterations; one sweep tries every site once
    burn: int = 100
    iters: int = 600
    lr: float = 0.05            # constant in the first half, then falls smoothly to lr / 10
    mu: float = 0.9             # SPRING momentum
    damping: tuple = (1e-3, 1e-5)
    max_step: float = 4.0       # longer SPRING steps are shortened to this length
    eval_batches: int = 16      # fresh batches of samples for the final numbers

    conv: str = 'fft'           # 'fft' or 'dense' (matrix product); same result, different speed
    dtype: str = 'float32'      # sampling and energies; the optimiser always solves in float64
    compile: bool = True        # torch.compile for the sampler, used on a GPU only
    chunk: int = 2 ** 24        # numbers per array when many flips are evaluated at once
    grad_chunk: int = 512
    diag_every: int = 50
    save_every: int = 100

    def __post_init__(self):
        self.damping = tuple(self.damping)
        if self.grids == 2:
            self.pairs, self.hidden = '', 0
        allowed = {'grids': (1, 2), 'filter': (3, 5), 'kernel': ('full', 'compact'),
                   'conv': ('dense', 'fft'), 'dtype': ('float32', 'float64')}
        for name, options in allowed.items():
            if getattr(self, name) not in options:
                raise ValueError(f'{name} must be one of {options}')
        if self.grids == 1 and self.pairs not in ('A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC'):
            raise ValueError('pairs must be A, B, C, AB, AC, BC or ABC')
        if self.kernel == 'compact' and self.L < 2 * CORE_RADIUS:
            raise ValueError(f'compact kernels need L >= {2 * CORE_RADIUS}: '
                             'smaller lattices have no distance for the tail')
        if self.L < 3 or self.k < 1:
            raise ValueError('L must be at least 3 and k at least 1')


# the only settings that may change when a run is resumed
RESUMABLE = {'iters', 'save_every', 'diag_every', 'compile', 'chunk', 'grad_chunk', 'conv',
             'lr', 'max_step', 'eval_batches', 'init_from'}


# ==========================================================================
# 2. Model
# ==========================================================================

def generator(cfg, name):
    # each weight table has its own random stream, so switching one part on or off
    # leaves the starting values of the others unchanged
    names = ['W', 'A', 'B', 'C', 'M', 'o']
    if name in names:
        stream = names.index(name)
    elif name[0] == 'V' and '_' not in name:
        stream = 10 + int(name[1:])
    else:                       # kernels of the two-grid model: K1, V1_2, V2_12, ...
        stream = 100 + int(name[1:].replace('_', ''))
    return torch.Generator().manual_seed(1000 * cfg.seed + stream)


class SymmetricKernel(nn.Module):
    """Turns a short list of weights into a kernel that is unchanged by rotations and mirrors.

    Offsets that a rotation or mirror maps onto each other form a shell and share one weight.
    Each weight is stored as theta = V * sqrt(number of copies), so that all of them have a
    similar effect on ln psi in training.
    """

    def __init__(self, cfg, name, size=None, start=None):
        super().__init__()
        L = cfg.L
        if size:        # small filter; on a lattice narrower than the filter its edges wrap round
            reach = range(-(size // 2), size // 2 + 1)
        else:           # every offset of the lattice once, by its shortest route
            reach = range(-((L - 1) // 2), L // 2 + 1)
        offsets = list(itertools.product(reach, repeat=2))
        shell_of = {d: tuple(sorted(map(abs, d), reverse=True)) for d in offsets}
        self.shells = sorted(set(shell_of.values()), key=lambda d: (d[0] ** 2 + d[1] ** 2, d))

        copies = torch.zeros(L * L, len(self.shells), dtype=torch.float64)
        for d, shell in shell_of.items():
            copies[(d[0] % L) * L + d[1] % L, self.shells.index(shell)] += 1
        r = torch.tensor([math.hypot(*d) for d in self.shells], dtype=torch.float64)

        self.compact = cfg.kernel == 'compact' and not size
        n_free = int((r < CORE_RADIUS).sum()) if self.compact else len(self.shells)
        scale = copies.sum(0)[:n_free] ** -0.5
        self.register_buffer('copies', copies, persistent=False)
        self.register_buffer('scale', scale, persistent=False)
        self.register_buffer('r_tail', r[n_free:], persistent=False)

        noise = cfg.init_noise * torch.randn(n_free + 1, dtype=torch.float64, generator=generator(cfg, name))
        theta = noise[:n_free]
        for shell, value in (start or {}).items():
            i = self.shells.index(shell)
            theta[i] = value / scale[i]
        self.theta = nn.Parameter(theta.clone())
        # tail c / r^p; nothing here depends on L, so compact weights carry over to any lattice
        self.tail = nn.Parameter(torch.stack([noise[-1], noise.new_tensor(TAIL_POWER)])) if self.compact else None

    def values(self):
        # one number per shell
        v = self.theta * self.scale
        if self.compact:
            c, p = self.tail.unbind()
            v = torch.cat([v, c * self.r_tail ** -p])
        return v

    def forward(self):
        # the kernel as a flat table over all L x L offsets
        return self.copies @ self.values()


class SiteNetwork(nn.Module):
    """g(j) = o . tanh(M x(j) + b), with the same weights at every site."""

    def __init__(self, cfg):
        super().__init__()
        H = cfg.hidden
        self.M = nn.Parameter(torch.randn(H, cfg.k, dtype=torch.float64, generator=generator(cfg, 'M')))
        self.b = nn.Parameter(torch.zeros(H, dtype=torch.float64))
        self.o = nn.Parameter(0.01 * torch.randn(H, dtype=torch.float64, generator=generator(cfg, 'o')))

    def forward(self, x):
        return torch.tanh(x @ self.M.T + self.b) @ self.o


class ChainAnsatz(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.L, self.N, self.k = cfg.L, cfg.L ** 2, cfg.k
        self.pairs, self.conv = cfg.pairs, cfg.conv

        self.kernels = nn.ModuleDict()
        if self.pairs != 'A':
            self.kernels['W'] = SymmetricKernel(cfg, 'W', size=cfg.filter, start={(0, 0): 0.3, (1, 0): 0.1})
        for name in self.pairs:
            # every pair is counted from both ends, so this equals a nearest-neighbour pair factor J/(4h)
            start = {(1, 0): cfg.J / (8 * cfg.h)} if name == 'A' else None
            self.kernels[name] = SymmetricKernel(cfg, name, start=start)
        for n in range(2, cfg.k + 1):
            self.kernels[f'V{n}'] = SymmetricKernel(cfg, f'V{n}')
        self.site = SiteNetwork(cfg) if cfg.hidden else None

        x, y = torch.arange(self.N) // self.L, torch.arange(self.N) % self.L
        offset = (x[None] - x[:, None]) % self.L * self.L + (y[None] - y[:, None]) % self.L
        self.register_buffer('offset', offset, persistent=False)
        if self.pairs != 'A':
            # patch[i]: the sites whose fuzzy value changes when site i flips
            seen = self.kernels['W'].copies.sum(1).nonzero()[:, 0]
            patch = (x[:, None] + seen // self.L) % self.L * self.L + (y[:, None] + seen % self.L) % self.L
            self.register_buffer('patch', patch, persistent=False)

    # ---- full evaluation -----------------------------------------------------------------

    def operators(self, conv=None, flips=False):
        """All kernels in the form the convolution needs. Build once, reuse while the weights are fixed.

        flips=True adds the N x N matrices of the order 1 kernels, which single-flip updates read.
        """
        conv = conv or self.conv
        tables = {name: kernel() for name, kernel in self.kernels.items()}
        ops = {'conv': conv}
        if conv == 'dense':
            ops['slide'] = {name: v[self.offset] for name, v in tables.items()}
        else:       # the transform of a mirror-symmetric kernel is real
            ops['slide'] = {name: torch.fft.rfft2(v.view(self.L, self.L)).real for name, v in tables.items()}
        if flips:
            ops['rows'] = {name: tables[name][self.offset] for name in tables if name in 'WABC'}
        return ops

    def slide(self, ops, name, f):
        if ops['conv'] == 'dense':
            return f @ ops['slide'][name]
        grid = f.reshape(-1, self.L, self.L)
        return torch.fft.irfft2(torch.fft.rfft2(grid) * ops['slide'][name], s=(self.L, self.L)).reshape(f.shape)

    def fields(self, s, ops):
        """Everything order 1 is made of. s: (batch, N)."""
        q = {'s': s}
        if 'A' in self.pairs:
            q['As'] = self.slide(ops, 'A', s)
        if self.pairs != 'A':
            q['Ws'] = self.slide(ops, 'W', s)
            q['t'] = torch.tanh(q['Ws'])
        if 'B' in self.pairs:
            q['Bs'], q['Bt'] = self.slide(ops, 'B', s), self.slide(ops, 'B', q['t'])
        if 'C' in self.pairs:
            q['Ct'] = self.slide(ops, 'C', q['t'])
        return q

    def pair_terms(self, q):
        terms = {}
        if 'A' in self.pairs:
            terms['A'] = q['s'] * q['As']
        if 'B' in self.pairs:
            terms['B'] = 0.5 * (q['s'] * q['Bt'] + q['t'] * q['Bs'])
        if 'C' in self.pairs:
            terms['C'] = q['t'] * q['Ct']
        return terms

    def orders(self, q, ops):
        orders = [sum(self.pair_terms(q).values())]
        for n in range(2, self.k + 1):
            orders.append(self.slide(ops, f'V{n}', orders[-1]) * orders[0])
        return orders

    def per_site(self, q, ops):
        """Contribution of each site to ln psi."""
        orders = self.orders(q, ops)
        out = sum(orders)
        if self.site is not None:
            out = out + self.site(torch.stack(orders, dim=-1))
        return out

    def forward(self, s, ops=None, conv=None):
        ops = ops or self.operators(conv)
        return self.per_site(self.fields(s, ops), ops).sum(-1)

    # ---- single flips --------------------------------------------------------------------

    def flip(self, q, sites, ops):
        """Fields after flipping each of the M sites on its own: every array becomes (batch, M, N).

        Order 1 is updated instead of recomputed; the later orders need a full pass either way.
        """
        rows = ops['rows']
        d = -2 * q['s'][:, sites]                                           # (batch, M)
        new = {'s': q['s'][:, None] + d[..., None] * (self.offset[sites] == 0)}
        for name, field in (('A', 'As'), ('W', 'Ws'), ('B', 'Bs')):
            if field in q:
                new[field] = q[field][:, None] + d[..., None] * rows[name][sites]
        if 't' in q:
            patch = self.patch[sites]                                       # (M, P)
            index = patch.expand(len(d), -1, -1)
            dt = torch.tanh(new['Ws'].gather(2, index)) - q['t'][:, patch]
            new['t'] = q['t'][:, None].expand_as(new['s']).scatter_add(2, index, dt)
            for name, field in (('B', 'Bt'), ('C', 'Ct')):
                if field in q:
                    change = torch.bmm(dt.transpose(0, 1), rows[name][patch]).transpose(0, 1)
                    new[field] = q[field][:, None] + change
        return new


class MixedGrids(nn.Module):
    """Two fuzzy grids that read each other's scores at every later order (--grids 2).

    Arrays carry a grid axis of size 2 just before the site axis.
    """

    def __init__(self, cfg):
        super().__init__()
        self.L, self.N, self.k, self.conv = cfg.L, cfg.L ** 2, cfg.k, cfg.conv
        self.site = None
        self.kernels = nn.ModuleDict()
        # grid 1 starts as the raw spin, grid 2 as a blurred one
        for a, start in ((1, {(0, 0): 1.0}), (2, {(0, 0): 0.3, (1, 0): 0.1})):
            self.kernels[f'K{a}'] = SymmetricKernel(cfg, f'K{a}', size=cfg.filter, start=start)
        for a in (1, 2):
            self.kernels[f'V1_{a}'] = SymmetricKernel(cfg, f'V1_{a}', start={(1, 0): cfg.J / (8 * cfg.h)})
        for n in range(2, cfg.k + 1):
            for a, b in itertools.product((1, 2), repeat=2):
                self.kernels[f'V{n}_{a}{b}'] = SymmetricKernel(cfg, f'V{n}_{a}{b}')

        x, y = torch.arange(self.N) // self.L, torch.arange(self.N) % self.L
        offset = (x[None] - x[:, None]) % self.L * self.L + (y[None] - y[:, None]) % self.L
        self.register_buffer('offset', offset, persistent=False)
        # patch[i]: the sites whose fuzzy values change when site i flips
        seen = self.kernels['K1'].copies.sum(1).nonzero()[:, 0]
        patch = (x[:, None] + seen // self.L) % self.L * self.L + (y[:, None] + seen % self.L) % self.L
        self.register_buffer('patch', patch, persistent=False)

    def operators(self, conv=None, flips=False):
        conv = conv or self.conv
        v = {name: kernel() for name, kernel in self.kernels.items()}
        tables = {'K': torch.stack([v['K1'], v['K2']]), 'V1': torch.stack([v['V1_1'], v['V1_2']])}
        for n in range(2, self.k + 1):
            tables[f'V{n}'] = torch.stack([v[f'V{n}_{a}{b}'] for a in (1, 2) for b in (1, 2)]).view(2, 2, self.N)
        ops = {'conv': conv}
        if conv == 'dense':
            ops['slide'] = {name: t[..., self.offset] for name, t in tables.items()}
        else:
            ops['slide'] = {name: torch.fft.rfft2(t.unflatten(-1, (self.L, self.L))).real
                            for name, t in tables.items()}
        if flips:
            ops['rows'] = {name: tables[name][:, self.offset] for name in ('K', 'V1')}
        return ops

    def slide(self, ops, name, f):
        """f: (..., 2, N). K and V1 act on each grid alone; later kernels mix the two grids."""
        op = ops['slide'][name]
        mixes = name not in ('K', 'V1')
        if ops['conv'] == 'dense':
            return torch.einsum('...bi,abij->...aj' if mixes else '...ai,aij->...aj', f, op)
        z = torch.fft.rfft2(f.reshape(-1, 2, self.L, self.L))
        z = (z[:, None] * op).sum(2) if mixes else z * op
        return torch.fft.irfft2(z, s=(self.L, self.L)).reshape(f.shape)

    def fields(self, s, ops):
        q = {'s': s, 'Ks': self.slide(ops, 'K', s[:, None].expand(-1, 2, -1))}
        q['u'] = torch.tanh(q['Ks'])
        q['Vu'] = self.slide(ops, 'V1', q['u'])
        return q

    def orders(self, q, ops):
        orders = [q['u'] * q['Vu']]
        for n in range(2, self.k + 1):
            orders.append(self.slide(ops, f'V{n}', orders[-1]) * orders[0])
        return orders

    def per_site(self, q, ops):
        return sum(self.orders(q, ops)).sum(-2)

    def forward(self, s, ops=None, conv=None):
        ops = ops or self.operators(conv)
        return self.per_site(self.fields(s, ops), ops).sum(-1)

    def flip(self, q, sites, ops):
        """Fields after flipping each of the M sites on its own: a new axis of size M after the batch."""
        d = -2 * q['s'][:, sites]                                           # (batch, M)
        patch = self.patch[sites]                                           # (M, P)
        index = patch[None, :, None].expand(len(d), -1, 2, -1)              # (batch, M, 2, P)
        Ks = q['Ks'][:, None] + d[..., None, None] * ops['rows']['K'][:, sites].transpose(0, 1)
        du = torch.tanh(Ks.gather(3, index)) - q['u'][:, :, patch].transpose(1, 2)
        return {
            's': q['s'][:, None] + d[..., None] * (self.offset[sites] == 0),
            'Ks': Ks,
            'u': q['u'][:, None].expand_as(Ks).scatter_add(3, index, du),
            'Vu': q['Vu'][:, None] + torch.einsum('cmap,ampn->cman', du, ops['rows']['V1'][:, patch]),
        }


def build_model(cfg):
    return (MixedGrids if cfg.grids == 2 else ChainAnsatz)(cfg).to(DEVICE, getattr(torch, cfg.dtype))


def warm_start(model, cfg):
    """Load matching parameters from cfg.init_from; parts the source lacks keep their start values.

    Returns the saved Monte Carlo chains when the source has them in the right shape.

    """
    if not cfg.init_from:
        return None
    path = Path(cfg.init_from)
    if path.is_dir():
        path = path / 'checkpoint.pt' if (path / 'checkpoint.pt').exists() else path / 'model_params.pt'
    src = torch.load(path, map_location='cpu', weights_only=True)
    state = src['model'] if 'model' in src else src
    own = model.state_dict()
    wrong = [k for k, x in state.items() if k in own and own[k].shape != x.shape]
    if wrong:
        sys.exit(f'{path}: {wrong} have another shape. Only compact kernels carry over to another lattice size, '
                 'and filter must match; k and hidden too when there is a site network.')
    missing, _ = model.load_state_dict({k: x for k, x in state.items() if k in own}, strict=False)
    dropped = [k for k in state if k not in own]
    print(f'warm start from {path}; starting fresh: {missing or "nothing"}; not used: {dropped or "nothing"}')
    s = src.get('s') if 'model' in src else None
    return s if s is not None and tuple(s.shape) == (cfg.chains, model.N) else None


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# ==========================================================================
# 3. Sampler, local energy, observables
# ==========================================================================

class Sampler:
    """Metropolis: propose one flip, accept it with probability min(1, |psi_new / psi_old|^2)."""

    def __init__(self, model, cfg, s=None):
        self.model = model
        p = next(model.parameters())
        if s is None:
            s = 2 * torch.randint(0, 2, (cfg.chains, model.N), device=p.device) - 1
        self.s = s.to(p.device, p.dtype, copy=True)
        self.acceptance = torch.zeros(len(self.s), device=p.device)
        self.step = self._step
        if cfg.compile and DEVICE == 'cuda':
            # compiled code is cached per function, so clear it or later models hit the recompile limit
            torch.compiler.reset()
            self.step = torch.compile(self._step)

    def _step(self, q, per_site, ops, site, log_u):
        new = self.model.flip(q, site, ops)
        per_site_new = self.model.per_site(new, ops)[:, 0]
        # subtract site by site before summing: this keeps float32 rounding small
        accept = log_u < 2 * (per_site_new - per_site).sum(-1)
        q = {name: torch.where(accept.view(-1, *[1] * (x.dim() - 1)), new[name][:, 0], x) for name, x in q.items()}
        return q, torch.where(accept[:, None], per_site_new, per_site), accept

    @torch.no_grad()
    def sweep(self, n_sweeps):
        model, s = self.model, self.s
        ops = model.operators(flips=True)       # rebuilt on every call, because training moves the weights
        accepted = torch.zeros_like(self.acceptance)
        for _ in range(n_sweeps):
            # rebuilding once per sweep stops rounding from accumulating
            q = model.fields(s, ops)
            per_site = model.per_site(q, ops)
            order = torch.randperm(model.N, device=s.device)
            log_u = torch.rand(model.N, len(s), device=s.device, dtype=s.dtype).log_()
            for i in range(model.N):
                q, per_site, accept = self.step(q, per_site, ops, order[i:i + 1], log_u[i])
                accepted += accept
            s = q['s']
        self.s, self.q = s, q
        self.acceptance = accepted / (n_sweeps * model.N)
        return s


@torch.no_grad()
def flip_log_ratios(model, s, chunk, sites=None):
    """ln psi(s with site i flipped) - ln psi(s) for every site i in sites: (batch, M)."""
    ops = model.operators(flips=True)
    sites = torch.arange(model.N, device=s.device) if sites is None else sites
    out = []
    for c in s.split(max(1, chunk // (len(sites) * model.N))):
        q = model.fields(c, ops)
        out.append((model.per_site(model.flip(q, sites, ops), ops) - model.per_site(q, ops)[:, None]).sum(-1))
    return torch.cat(out)


def bond_sum(s, L):
    g = s.view(-1, L, L)
    return (g * (torch.roll(g, -1, 1) + torch.roll(g, -1, 2))).sum((1, 2)).double()


def local_energy(model, s, cfg):
    return -cfg.J * bond_sum(s, cfg.L) - cfg.h * flip_log_ratios(model, s, cfg.chunk).double().exp().sum(1)


def observable_names(L):
    r = range(1, L // 2 + 1)
    return [f'C_axis_{k}' for k in r] + [f'C_diag_{k}' for k in r] + ['m2', 'm4', 'S_qmin']


@torch.no_grad()
def observables(s, L):
    """Per configuration: correlations along the axis and the diagonal, m^2, m^4, S at the smallest q."""
    N = L * L
    power = torch.fft.rfft2(s.view(-1, L, L)).abs() ** 2
    corr = torch.fft.irfft2(power, s=(L, L)) / N
    r = torch.arange(1, L // 2 + 1, device=s.device)
    axis = 0.5 * (corr[:, r, 0] + corr[:, 0, r])
    diag = 0.5 * (corr[:, r, r] + corr[:, r, L - r])
    m2 = s.mean(1, keepdim=True) ** 2
    s_q = 0.5 * (power[:, 1, 0] + power[:, 0, 1])[:, None] / N
    return torch.cat([axis, diag, m2, m2 ** 2, s_q], dim=1).double()


@torch.no_grad()
def effective_coupling(model, s, chunk):
    # pair coupling learned by the whole model, between site 0 and sites (r, 0) and (r, r)
    L = model.L
    r = torch.arange(1, L // 2 + 1, device=s.device)
    sites = torch.cat([r * L, r * L + r])
    flipped = s.clone()
    flipped[:, 0] *= -1
    change = flip_log_ratios(model, flipped, chunk, sites) - flip_log_ratios(model, s, chunk, sites)
    j = (s[:, :1] * s[:, sites] * change / 4).double().mean(0).tolist()
    names = [f'Jeff_axis_{k}' for k in r.tolist()] + [f'Jeff_diag_{k}' for k in r.tolist()]
    return dict(zip(names, j))


def log_jacobian(model, s, chunk):
    """O[c, p] = d ln psi(s_c) / d theta_p, parameters in model.parameters() order."""
    params = {name: p.detach() for name, p in model.named_parameters()}

    # FFT here whatever cfg.conv is: a per-sample gradient through the N x N matrices needs far more memory
    def log_psi(p, x):
        return functional_call(model, p, (x[None],), {'conv': 'fft'})[0]

    g = vmap(grad(log_psi), in_dims=(None, 0), chunk_size=chunk)(params, s)
    return torch.cat([g[name].flatten(1) for name in params], dim=1).detach()


def all_configurations(cfg):
    N = cfg.L ** 2
    index = torch.arange(2 ** N, device=DEVICE)
    return index, (1 - 2 * ((index[:, None] >> torch.arange(N, device=DEVICE)) & 1)).to(getattr(torch, cfg.dtype))


def apply_hamiltonian(v, index, diagonal, cfg):
    return diagonal * v - cfg.h * sum(v[index ^ (1 << i)] for i in range(cfg.L ** 2))


def exact_ground_energy(cfg):
    """Exact ground-state energy per site, by listing all 2^N grids (only for L <= 4)."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    index, s = all_configurations(cfg)
    diagonal = -cfg.J * bond_sum(s, cfg.L)

    def matvec(v):
        v = torch.as_tensor(np.ravel(v), dtype=torch.float64, device=DEVICE)
        return apply_hamiltonian(v, index, diagonal, cfg).cpu().numpy()

    H = LinearOperator((len(index),) * 2, matvec=matvec, dtype=np.float64)
    return float(eigsh(H, k=1, which='SA', return_eigenvectors=False)[0]) / cfg.L ** 2


# ==========================================================================
# 4. SPRING
# ==========================================================================

@torch.no_grad()
def spring_direction(O, e_loc, previous, mu, damping, want_spectrum=False):
    """Natural-gradient step with momentum: argmin |O x - eps|^2 + damping |x - mu previous|^2."""
    n, P = O.shape
    O = O.double()
    O = (O - O.mean(0)) / n ** 0.5
    residual = (e_loc - e_loc.mean()) / n ** 0.5 - mu * (O @ previous)
    # both forms give the same step; solve the smaller system
    A = O.T @ O if P <= n else O @ O.T
    spectrum = {}
    if want_spectrum:
        eig = torch.linalg.eigvalsh(A)
        spectrum = {'eig_max': eig[-1].item(), 'eig_min': eig[0].item(),
                    'n_above_damping': int((eig > damping).sum())}
    A.diagonal().add_(damping)
    chol = torch.linalg.cholesky(A)
    if P <= n:
        x = torch.cholesky_solve((O.T @ residual)[:, None], chol)[:, 0]
    else:
        x = O.T @ torch.cholesky_solve(residual[:, None], chol)[:, 0]
    return mu * previous + x, spectrum


# ==========================================================================
# 5. Training
# ==========================================================================

@torch.no_grad()
def sizes_per_site(model, s):
    """Typical (root mean square) size per site of the pieces of ln psi."""
    def rms(x):
        return x.pow(2).mean().sqrt().item()

    ops = model.operators()
    q = model.fields(s, ops)
    orders = model.orders(q, ops)
    if isinstance(model, MixedGrids):
        out = {f'size_K{a}s': rms(q['Ks'][:, a - 1]) for a in (1, 2)}
        return out | {f'size_order{n}_{a}': rms(f[:, a - 1]) for n, f in enumerate(orders, 1) for a in (1, 2)}
    out = {'size_Ws': rms(q['Ws'])} if 'Ws' in q else {}
    out |= {f'size_{name}': rms(f) for name, f in model.pair_terms(q).items()}
    out |= {f'size_order{n}': rms(f) for n, f in enumerate(orders, 1)}
    if model.site is not None:
        out['size_g'] = rms(model.site(torch.stack(orders, dim=-1)))
    return out


@torch.no_grad()
def kernel_values(model):
    out = {}
    for name, kernel in model.kernels.items():
        out |= {f'{name}_{a}_{b}': v for (a, b), v in zip(kernel.shells, kernel.values().tolist())}
        if kernel.compact:
            out |= {f'{name}_c': kernel.tail[0].item(), f'{name}_p': kernel.tail[1].item()}
    return out


@torch.no_grad()
def pair_weights(model):
    # v3 counts each pair of spins once, this model twice, hence the factor 2
    if 'A' not in model.kernels:        # no raw-spin pair term: keep v3's columns, but empty
        kernel = next(k for name, k in model.kernels.items() if name not in ('W', 'K1', 'K2'))
        return {f'v_{a}_{b}': '' for a, b in kernel.shells if a > 0}
    kernel = model.kernels['A']
    return {f'v_{a}_{b}': 2 * x for (a, b), x in zip(kernel.shells, kernel.values().tolist()) if a > 0}


@torch.no_grad()
def evaluate(model, cfg, sampler):
    """Final numbers on fresh samples. Error bars: jackknife over chains, which are independent."""
    N, names, r = model.N, observable_names(cfg.L), cfg.L // 2
    sampler.sweep(cfg.burn)
    total = 0
    for _ in range(cfg.eval_batches):
        s = sampler.sweep(cfg.sweeps)
        e = local_energy(model, s, cfg)
        total = total + torch.cat([torch.stack([e, e ** 2], dim=1), observables(s, cfg.L)], dim=1)
    x = total / cfg.eval_batches                    # chain averages
    col = {name: i for i, name in enumerate(['e', 'e2'] + names)}

    def statistics(mean):
        e, e2, m2, m4, axis, diag = (mean[..., col[c]] for c in
                                     ('e', 'e2', 'm2', 'm4', f'C_axis_{r}', f'C_diag_{r}'))
        return torch.stack([e / N, (e2 - e ** 2) / N, axis, diag, m2, 1 - m4 / (3 * m2 ** 2)], dim=-1)

    n = len(x)
    value = statistics(x.mean(0))
    left_out = statistics((x.sum(0) - x) / (n - 1))
    error = ((n - 1) / n * ((left_out - left_out.mean(0)) ** 2).sum(0)).sqrt()
    out = {}
    for name, v, err in zip(['E_site', 'E_var_site', f'C_axis_{r}', f'C_diag_{r}', 'm2', 'binder'],
                            value.tolist(), error.tolist()):
        out |= {name: v, f'{name}_err': err}
    return out


def write_csv(rows, path):
    if not rows:
        return
    names = list(dict.fromkeys(k for row in rows for k in row))
    tmp = f'{path}.tmp'
    with open(tmp, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=names, restval='')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)       # atomic: a kill mid-write never leaves a broken file


def save_checkpoint(run_dir, state):
    path = run_dir / 'checkpoint.pt'
    torch.save(state, f'{path}.tmp')
    os.replace(f'{path}.tmp', path)
    write_csv(state['rows'], run_dir / 'train_log.csv')


def clock():
    if DEVICE == 'cuda':
        torch.cuda.synchronize()
    return time.perf_counter()


def learning_rate(cfg, it):
    half = 2 * it / max(cfg.iters - 1, 1) - 1       # -1 to 0 in the first half, 0 to 1 in the second
    return cfg.lr * 0.1 ** max(0.0, half)


def interrupt(signum, frame):
    raise KeyboardInterrupt


def train(cfg, run_dir, ckpt=None, log_every=20):
    torch.manual_seed(1000 + cfg.seed)
    model = build_model(cfg)
    # also on resume, so kernel_change is measured from the same starting point
    s = warm_start(model, cfg)
    params = list(model.parameters())
    sizes = [p.numel() for p in params]
    kernels = list(model.kernels.parameters())
    kernels_0 = [k.detach().clone() for k in kernels]
    names = observable_names(cfg.L)
    device_name = torch.cuda.get_device_name() if DEVICE == 'cuda' else 'cpu'

    phi = torch.zeros(sum(sizes), dtype=torch.float64, device=DEVICE)
    rows, start, wall = [], 0, 0.0
    if ckpt is not None:
        model.load_state_dict(ckpt['model'])
        phi, s, rows = ckpt['phi'].to(DEVICE), ckpt['s'], ckpt['rows']
        start, wall = ckpt['next_iter'], ckpt['wall']
    sampler = Sampler(model, cfg, s)
    print(f'{run_dir.name}: {sum(sizes)} parameters on {device_name}, iterations {start} to {cfg.iters}')
    if ckpt is None:
        sampler.sweep(cfg.burn)
    else:
        torch.set_rng_state(ckpt['rng_cpu'])
        if ckpt['rng_cuda'] is not None and len(ckpt['rng_cuda']) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(ckpt['rng_cuda'])

    # state after the last completed iteration; this is what gets saved, so an
    # interrupt in the middle of an iteration never leaves a half-updated checkpoint
    def take_snapshot(next_iter):
        return {
            'next_iter': next_iter,
            'model': {k: p.detach().clone() for k, p in model.state_dict().items()},
            'phi': phi.clone(),
            's': sampler.s.clone(),
            'wall': wall,
            'cfg': asdict(cfg),
            'rows': rows[:],
            'rng_cpu': torch.get_rng_state(),
            'rng_cuda': torch.cuda.get_rng_state_all() if DEVICE == 'cuda' else None,
        }

    snapshot = take_snapshot(start)
    error = None
    old_term = signal.signal(signal.SIGTERM, interrupt)
    try:
        for it in range(start, cfg.iters):
            lr = learning_rate(cfg, it)
            damping = cfg.damping[0] * (cfg.damping[1] / cfg.damping[0]) ** (it / max(cfg.iters - 1, 1))
            full_diag = it % cfg.diag_every == 0

            t0 = clock()
            s = sampler.sweep(cfg.sweeps)
            t1 = clock()
            e_loc = local_energy(model, s, cfg)
            t2 = clock()
            obs = observables(s, cfg.L)
            O = log_jacobian(model, s, cfg.grad_chunk)
            t3 = clock()
            # before the update: these weights produced s
            j_eff = effective_coupling(model, s, cfg.chunk) if full_diag else {}
            extra = sizes_per_site(model, s)
            kernel_row = kernel_values(model) if full_diag else {}
            v_now = pair_weights(model)
            t4 = clock()
            phi, spectrum = spring_direction(O, e_loc, phi, cfg.mu, damping, full_diag)
            step_norm = phi.norm().item()
            if not math.isfinite(step_norm):
                raise FloatingPointError(f'non-finite SPRING step at iteration {it}')
            update = -lr * min(1.0, cfg.max_step / max(step_norm, 1e-12)) * phi
            with torch.no_grad():
                for p, u in zip(params, update.split(sizes)):
                    p.add_(u.view_as(p).to(p.dtype))
            t5 = clock()
            wall += (t3 - t0) + (t5 - t4)

            with torch.no_grad():
                moved = sum(((k - k0) ** 2).sum() for k, k0 in zip(kernels, kernels_0))
                kernel_change = float((moved / sum((k0 ** 2).sum() for k0 in kernels_0)) ** 0.5)
            mean_obs = dict(zip(names, obs.mean(0).tolist()))
            acc = sampler.acceptance
            row = {
                # ---- same names, order and meaning as in resnet_jastrow_v3.py
                'iter': it,
                'wall': wall,
                'E_site': e_loc.mean().item() / model.N,
                'E_site_err': e_loc.std().item() / len(s) ** 0.5 / model.N,
                'E_var_site': e_loc.var().item() / model.N,
                **mean_obs,
                'binder': 1 - mean_obs['m4'] / (3 * mean_obs['m2'] ** 2),
                'step_norm': step_norm,
                'clipped': step_norm > cfg.max_step,
                'damping': damping,
                'param_norm': float(sum((p.detach() ** 2).sum() for p in params) ** 0.5),
                'kernel_change': kernel_change,
                'W_even_norm': '', 'W_odd_norm': '', 'U_norm': '',
                'acc': acc.mean().item(),
                'acc_min': acc.min().item(),
                'acc_max': acc.max().item(),
                'frozen_chains': int((acc == 0).sum()),
                't_sweep': t1 - t0,
                't_energy': t2 - t1,
                't_jacobian': t3 - t2,
                't_solve': t5 - t4,
                **spectrum,
                **j_eff,
                **v_now,
                # ---- this architecture
                'lr': lr,
                **extra,
                **kernel_row,
            }
            rows.append(row)
            snapshot = take_snapshot(it + 1)

            if it % log_every == 0 or it == cfg.iters - 1:
                r = cfg.L // 2
                print(f'{it:5d} | E/N {row["E_site"]:.7f} +- {row["E_site_err"]:.1e} | '
                      f'var/N {row["E_var_site"]:.2e} | C({r},0) {row[f"C_axis_{r}"]:.4f} | '
                      f'binder {row["binder"]:.3f} | acc {row["acc"]:.2f} | '
                      f'step {step_norm:.2f}{" clipped" if row["clipped"] else ""} | {t5 - t0:.2f} s')
            if (it + 1) % cfg.save_every == 0:
                save_checkpoint(run_dir, snapshot)
    except KeyboardInterrupt:
        print(f'stopped after {snapshot["next_iter"]} iterations')
    except Exception as e:      # out of memory, failed solve, ...: save first, then re-raise
        print(f'{type(e).__name__}: saving the last completed iteration before stopping')
        error = e

    # a second Ctrl-C must not interrupt the final save
    old_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        save_checkpoint(run_dir, snapshot)
        torch.save(snapshot['model'], run_dir / 'model_params.pt')
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
    if error is not None:
        raise error
    if snapshot['next_iter'] < cfg.iters:
        print(f'resume with: python -u {Path(__file__).name} --resume {run_dir}')
        return

    print(f'measuring final numbers on {cfg.eval_batches} x {cfg.chains} fresh samples')
    results = evaluate(model, cfg, sampler)
    results |= {
        'parameters': sum(sizes), 'device': device_name, 'torch': torch.__version__,
        'wall': wall, 'clipped_iterations': sum(r['clipped'] for r in rows), 'settings': asdict(cfg),
    }
    if cfg.L <= 4:
        results['E_site_exact'] = exact_ground_energy(cfg)
    (run_dir / 'results.json').write_text(json.dumps(results, indent=2))
    for name in ('E_site', 'E_var_site', f'C_diag_{cfg.L // 2}', 'binder'):
        print(f'  {name:12s} {results[name]:.8g} +- {results[name + "_err"]:.1e}')
    if cfg.L <= 4:
        print(f'  exact E_site {results["E_site_exact"]:.8f}')
    print(f'finished, results in {run_dir}')


# ==========================================================================
# 6. Checks before training (--check)
# ==========================================================================

ARCHITECTURES = {
    'original': dict(pairs='A', hidden=0),
    '1. fuzzy-pair chain': dict(pairs='ABC', hidden=0),
    '2. site network': dict(pairs='A', hidden=8),
    '3. combined': dict(pairs='ABC', hidden=8),
    '4. two mixed grids': dict(grids=2),
}
# size table of the plan, plus the two-grid model (k = 3, 5x5 filter): L = 8, 16, 32 with full kernels, then compact
SIZE_TABLE = {
    'original': (45, 135, 459, 24),
    '1. fuzzy-pair chain': (81, 231, 771, 46),
    '2. site network': (85, 175, 499, 64),
    '3. combined': (121, 271, 811, 86),
    '4. two mixed grids': (162, 462, 1542, 92),
}


def reference_log_psi(model, s):
    """ln psi of one L x L grid, written directly from the plan's equations with plain loops."""
    L = model.L

    def slide(name, f):
        kernel = model.kernels[name]
        value = dict(zip(kernel.shells, kernel.values().tolist()))
        reach = range(-2, 3) if name[0] in 'WK' else range(-((L - 1) // 2), L // 2 + 1)
        out = np.zeros((L, L))
        for x, y, dx, dy in itertools.product(range(L), range(L), reach, reach):
            shell = (max(abs(dx), abs(dy)), min(abs(dx), abs(dy)))
            out[x, y] += value.get(shell, 0.0) * f[(x + dx) % L, (y + dy) % L]
        return out

    if isinstance(model, MixedGrids):
        u = [np.tanh(slide(f'K{a}', s)) for a in (1, 2)]
        first = [u[a - 1] * slide(f'V1_{a}', u[a - 1]) for a in (1, 2)]
        f, total = first, sum(x.sum() for x in first)
        for n in range(2, model.k + 1):
            f = [first[a - 1] * sum(slide(f'V{n}_{a}{b}', f[b - 1]) for b in (1, 2)) for a in (1, 2)]
            total += sum(x.sum() for x in f)
        return total

    f1 = np.zeros((L, L))
    if model.pairs != 'A':
        t = np.tanh(slide('W', s))
    if 'A' in model.pairs:
        f1 += s * slide('A', s)
    if 'B' in model.pairs:
        f1 += 0.5 * (s * slide('B', t) + t * slide('B', s))
    if 'C' in model.pairs:
        f1 += t * slide('C', t)
    f = [f1]
    for n in range(2, model.k + 1):
        f.append(slide(f'V{n}', f[-1]) * f1)
    total = sum(x.sum() for x in f)
    if model.site is not None:
        M, b, o = (p.detach().cpu().numpy() for p in (model.site.M, model.site.b, model.site.o))
        for x, y in itertools.product(range(L), range(L)):
            total += o @ np.tanh(M @ np.array([fn[x, y] for fn in f]) + b)
    return total


@torch.no_grad()
def randomize(model, size=0.05):
    # the starting weights are nearly zero in places; larger ones make every term matter in a check
    for name, p in model.named_parameters():
        if not name.endswith('tail'):
            p.add_(size * torch.randn_like(p))
        else:
            p.copy_(torch.stack([size * torch.randn_like(p[0]), 1 + torch.rand_like(p[1])]))


def self_check(cfg):
    torch.manual_seed(1000 + cfg.seed)
    passed = []

    def report(name, value, limit):
        passed.append(value <= limit)
        print(f'  {"PASS" if passed[-1] else "FAIL"}  {name}: {value:.1e} (limit {limit:.0e})')

    print('parameter counts against the size table of the plan')
    for arch, switches in ARCHITECTURES.items():
        sizes = [Config(L=L, kernel=kernel, **switches)
                 for L, kernel in ((8, 'full'), (16, 'full'), (32, 'full'), (32, 'compact'))]
        counts = tuple(count_parameters(build_model(c)) for c in sizes)
        passed.append(counts == SIZE_TABLE[arch])
        print(f'  {"PASS" if passed[-1] else "FAIL"}  {arch}: {counts}')

    def make(**switches):
        c = Config(**{**asdict(cfg), 'dtype': 'float64', 'init_from': '', 'grids': 1, **switches})
        model = build_model(c)
        randomize(model)
        return model

    L, N = cfg.L, cfg.L ** 2
    s = (2 * torch.randint(0, 2, (16, N), device=DEVICE) - 1).double()
    grid = s.view(-1, L, L)
    moved = {
        'all spins flipped': -grid,
        'shifted': torch.roll(grid, (1, 2), (1, 2)),
        'rotated': torch.rot90(grid, 1, (1, 2)),
        'mirrored': grid.flip(2),
    }
    for arch, switches in ARCHITECTURES.items():
        print(f'{arch}, L = {L}, {cfg.kernel} kernels')
        model = make(**switches)
        with torch.no_grad():
            out = model(s)
            slow = torch.tensor([reference_log_psi(model, g) for g in grid.cpu().numpy()], device=DEVICE)
            report('ln psi against the equations written as plain loops', (out - slow).abs().max().item(), 1e-10)
            report('matrix and FFT convolution agree', 
                   (model(s, conv='dense') - model(s, conv='fft')).abs().max().item(), 1e-10)
            for name, g in moved.items():
                report(f'ln psi unchanged when {name}', (model(g.reshape(-1, N)) - out).abs().max().item(), 1e-10)
            every = (s[:, None] * (1 - 2 * torch.eye(N, device=DEVICE, dtype=s.dtype))).view(-1, N)
            exact = model(every).view(-1, N) - out[:, None]
            report('change after each single flip against full evaluations', 
                   (flip_log_ratios(model, s, cfg.chunk) - exact).abs().max().item(), 1e-10)
            single = copy.deepcopy(model).float()
            report('the same in float32', 
                   (flip_log_ratios(single, s.float(), cfg.chunk) - exact).abs().max().item(), 1e-4)

        O = log_jacobian(model, s, cfg.grad_chunk)
        v = torch.randn(O.shape[1], dtype=O.dtype, device=DEVICE)
        plus, minus = copy.deepcopy(model), copy.deepcopy(model)
        with torch.no_grad():
            for sign, m in ((1, plus), (-1, minus)):
                for p, u in zip(m.parameters(), v.split([p.numel() for p in m.parameters()])):
                    p.add_(sign * 1e-5 * u.view_as(p))
            slope = (plus(s) - minus(s)) / 2e-5
        report('gradients against finite differences, relative', 
               ((O @ v - slope).norm() / slope.norm()).item(), 1e-6)

    print('limits: switching a part off gives the parent model exactly')
    with torch.no_grad():
        for hidden in (0, 8):
            child = make(pairs='ABC', hidden=hidden)
            parent = make(pairs='A', hidden=hidden)
            state = child.state_dict()
            parent.load_state_dict({name: state[name] for name in parent.state_dict()})
            for name in 'BC':
                for p in child.kernels[name].parameters():
                    p.zero_()
            report(f'B = C = 0, {"with" if hidden else "without"} site network', 
                   (child(s) - parent(s)).abs().max().item(), 0.0)
        for pairs in ('A', 'ABC'):
            child = make(pairs=pairs, hidden=8)
            parent = make(pairs=pairs, hidden=0)
            state = child.state_dict()
            parent.load_state_dict({name: state[name] for name in parent.state_dict()})
            child.site.o.zero_()
            report(f'o = 0, pairs {pairs}', (child(s) - parent(s)).abs().max().item(), 0.0)

        # grid 1 = the raw spin and grid 2 silent: the original model with A = tanh(1)^2 V1_1
        child, parent = make(grids=2), make(pairs='A', hidden=0)
        child.kernels['K1'].theta.zero_()[0] = 1.0
        for p in child.kernels['V1_2'].parameters():
            p.zero_()
        for n, name in enumerate(['A'] + [f'V{n}' for n in range(2, cfg.k + 1)], 1):
            source = child.kernels['V1_1' if n == 1 else f'V{n}_11']
            parent.kernels[name].load_state_dict(source.state_dict())
        parent.kernels['A'].theta.mul_(math.tanh(1) ** 2)
        if parent.kernels['A'].compact:
            parent.kernels['A'].tail[0] *= math.tanh(1) ** 2
        report('two grids with the second one silent = original', (child(s) - parent(s)).abs().max().item(), 1e-10)

    print(f'sampler, {"two mixed grids" if cfg.grids == 2 else f"pairs {cfg.pairs}, hidden {cfg.hidden}"}, {cfg.dtype}')
    model = build_model(cfg)
    s_init = warm_start(model, cfg)
    if not cfg.init_from:
        randomize(model)
    sampler = Sampler(model, cfg, s_init)
    sampler.sweep(cfg.burn)
    ratios, energies = [], []
    for _ in range(10):
        st = sampler.sweep(cfg.sweeps)
        ratios.append((2 * flip_log_ratios(model, st, cfg.chunk).double()).exp().mean(1))
        energies.append(local_energy(model, st, cfg) / N)
    with torch.no_grad():
        fresh = model.fields(sampler.s, model.operators())
        report('fields carried along by the sampler against a rebuild', 
               max((sampler.q[name] - x).abs().max().item() for name, x in fresh.items()),
               1e-10 if cfg.dtype == 'float64' else 1e-4)

    def distance(samples, target, name):
        # average over time within each chain first: chains are independent, their samples are not
        x = torch.stack(samples).mean(0)
        mean, err = x.mean().item(), x.std().item() / len(x) ** 0.5
        print(f'        {name}: {mean:.6f} +- {err:.6f}, expected {target:.6f}')
        return abs(mean - target) / err

    report('sampler test, distance in standard errors', 
           distance(ratios, 1.0, 'average of (psi after flip / psi before)^2'), 4.0)
    if L <= 4:
        # sum over all 2^N grids: no sampling and no local energy involved
        index, every = all_configurations(cfg)
        with torch.no_grad():
            ops = model.operators()
            lp = torch.cat([model(c, ops) for c in every.split(8192)]).double()
        psi = (lp - lp.max()).exp()
        H_psi = apply_hamiltonian(psi, index, -cfg.J * bond_sum(every, L), cfg)
        report('energy test, distance in standard errors', 
               distance(energies, (psi @ H_psi / (psi @ psi)).item() / N, 'sampled energy per site'), 4.0)

    print(f'seconds per training iteration for {cfg.chains} chains and {cfg.sweeps} sweeps on ' \
          f'{torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu"}, estimated from one sweep')
    for dtype, conv in itertools.product(('float32', 'float64'), ('dense', 'fft')):
        c = Config(**{**asdict(cfg), 'dtype': dtype, 'conv': conv, 'init_from': ''})
        sampler = Sampler(build_model(c), c)
        sampler.sweep(1)
        t0 = clock()
        sampler.sweep(1)
        t1 = clock()
        local_energy(sampler.model, sampler.s, c)
        print(f'  --dtype {dtype} --conv {conv}: {(t1 - t0) * cfg.sweeps + clock() - t1:.2f} s')

    print('all checks passed' if all(passed) else 'SOME CHECKS FAILED')
    return all(passed)


# ==========================================================================
# 7. Command line
# ==========================================================================

def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    parser.add_argument('--out_dir', default='runs')
    parser.add_argument('--run_name', default=None)
    parser.add_argument('--resume', default=None, metavar='RUN_DIR', help='run folder to continue')
    parser.add_argument('--check', action='store_true', help='run the tests and exit')
    for f in fields(Config):
        if isinstance(f.default, bool):
            kind = dict(action=argparse.BooleanOptionalAction)
        elif isinstance(f.default, tuple):
            kind = dict(nargs=2, type=float, metavar=('START', 'END'))
        else:
            kind = dict(type=type(f.default))
        parser.add_argument(f'--{f.name}', default=None, help=f'default: {f.default}', **kind)
    
    # Parse only known args to ignore internal Jupyter notebook configuration flags
    args, unknown = parser.parse_known_args()
    given = {f.name: getattr(args, f.name) for f in fields(Config) if getattr(args, f.name) is not None}

    if given.get('grids') == 2 and ('pairs' in given or 'hidden' in given):
        parser.error('--grids 2 has no pair terms and no site network: drop --pairs and --hidden')

    if args.resume:
        run_dir = Path(args.resume)
        if not (run_dir / 'checkpoint.pt').exists():
            sys.exit(f'no checkpoint.pt in {run_dir}')
        ckpt = torch.load(run_dir / 'checkpoint.pt', map_location='cpu', weights_only=True)
        if 'rows' not in ckpt:
            sys.exit('this checkpoint is from the first version of the script: start a new run with ' \
                     f'--init_from {run_dir} instead')
        saved = {'grids': 1, **ckpt['cfg']}
        changed = sorted(k for k, x in given.items()
                         if (tuple(x) if k == 'damping' else x) != saved[k] and k not in RESUMABLE)
        if changed:
            sys.exit(f'the saved run used different settings for {changed}; start a new run instead')
        train(Config(**{**saved, **given}), run_dir, ckpt)
        return

    try:
        cfg = Config(**given)
    except ValueError as e:
        parser.error(str(e))
    if args.check:
        sys.exit(0 if self_check(cfg) else 1)

    parts = 'grids2' if cfg.grids == 2 else f'{cfg.pairs}_site{cfg.hidden}'
    name = args.run_name or (f'{parts}_k{cfg.k}_f{cfg.filter}_{cfg.kernel}'
                             f'_L{cfg.L}_h{cfg.h:g}_s{cfg.seed}')
    run_dir = Path(args.out_dir) / name
    if (run_dir / 'checkpoint.pt').exists():
        parser.error(f'{run_dir} already exists: use --resume {run_dir} or another --run_name')
    run_dir.mkdir(parents=True, exist_ok=True)
    train(cfg, run_dir)


if __name__ == '__main__':
    main()
