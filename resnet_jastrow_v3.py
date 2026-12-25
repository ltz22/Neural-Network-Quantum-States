# -*- coding: utf-8 -*-
"""
Shallow 2D ResNet + feature Jastrow (model MF) for the square-lattice TFIM, optionally with
the spin Jastrow of M3.

H = -J sum_<ij> Z_i Z_j - h sum_i X_i, periodic L x L lattice.

ln psi(s) = 1/2 sum_{i != j} v(r_ij) s_i s_j        spin Jastrow, only with --spin_jastrow
          + 1/2 [R(s) + R(-s)]                       ResNet
          + B(s)                                     feature Jastrow

R(s) = sum_i mix . a(i),   a(i) = gelu(last ResNet layer at site i),   g(i) = U^T a(i)
f_even(i) = [g(i; s) + g(i; -s)] / 2    does not change when every spin flips
f_odd(i)  = [g(i; s) - g(i; -s)] / 2    changes sign when every spin flips
B(s) = sum_{p in even, odd} 1/2 sum_{i != j} sum_{a,b} W^p_ab(r_ij) f^p_a(i) f^p_b(j)

g(i) are K learned numbers that summarize the 5x5 patch around site i (for one block), so each
term of B links two patches at any distance. The odd features behave like the spin itself, so
odd x odd products cover what the spin Jastrow did (pairs at any distance); even x even
products add correlations of more than two spins. --feat_split (default) gives the two parities
their own weights. --no-feat_split ties them (W^even = W^odd), which is the M3F model of
jastrow_v2_L16. W starts at zero.

Models:
  default                                   MF:  ResNet + feature Jastrow, no spin Jastrow
  --spin_jastrow --no-feat_split            M3F: as in run jastrow_v2_L16
  --spin_jastrow --feat 0                   M3

Everything a run produces goes to <out_dir>/<run_name>/:
  checkpoint.pt     everything needed to resume; written every --save_every
                    iterations and on Ctrl-C, SIGTERM or a crash
  train_log.csv     one row per iteration
  model_params.pt   plain state_dict

Usage:
  # MF from scratch
  python -u resnet_jastrow_2d.py --out_dir runs --run_name MF_L16
  # comparison run: M3F with the same settings
  python -u resnet_jastrow_2d.py --out_dir runs --run_name M3F_L16_b --spin_jastrow --no-feat_split
  # warm start from any earlier run (folder, checkpoint.pt or model_params.pt); unused parameters are dropped
  python -u resnet_jastrow_2d.py --out_dir runs --run_name MF_warm --init_from runs/jastrow_v2_L16
  # resume
  python -u resnet_jastrow_2d.py --resume runs/MF_L16
  # self-test of the fast flip updates, the sampler and the local energy (no training)
  python -u resnet_jastrow_2d.py --check
"""

import argparse
import copy
import csv
import datetime
import math
import os
import signal
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = True


# ==========================================================================
# 1. Configuration (every field is also a command-line flag, except FIXED)
# ==========================================================================

@dataclass
class Config:
    L: int = 16
    h: float = 3.05
    J: float = 1.0
    seed: int = 0

    n: int = 1                  # residual blocks, two conv layers each
    channels: int = 8
    lift: int = 1
    mix_scale: float = 0.1

    spin_jastrow: bool = False  # the spin Jastrow v(r) s_i s_j of M3
    v_range: str = 'full'       # its distances: 'full', 'cut' (within the ResNet's reach), 'nn', 'cross'
    scale_v: bool = True

    feat: int = 2               # feature channels K in the feature Jastrow; 0 turns it off
    feat_split: bool = True     # separate weights for odd x odd and even x even feature products
    feat_range: str = 'full'    # 'full': all distances; 'far': only beyond the ResNet's reach
    init_from: str = ''         # run folder, checkpoint.pt or model_params.pt to warm-start from

    chains: int = 4096
    sweeps: int = 4
    burn: int = 100
    iters: int = 1500
    lr: float = 0.02
    mu: float = 0.9
    damping: tuple = (1e-3, 1e-5)
    max_step: float = 4.0

    flip_chunk: int = 131072
    grad_chunk: int = 512
    diag_every: int = 50
    save_every: int = 100
    compile: bool = True

    @property
    def pair_range(self):
        return 4 * self.n + (2 if self.lift == 3 else 0)


FIXED = {'lift'}
# the only settings that may change when a run is resumed
RESUMABLE = {'iters', 'save_every', 'diag_every', 'compile', 'flip_chunk', 'grad_chunk',
             'lr', 'max_step', 'init_from'}
# values for settings that older checkpoints did not store (M3 and M3F runs)
LEGACY = {'feat': 0, 'feat_range': 'full', 'init_from': '', 'spin_jastrow': True, 'feat_split': False}


# ==========================================================================
# 2. Jastrow factors: one weight per symmetry-distinct offset
# ==========================================================================

def symmetry_shells(L, keep):
    """Group the offsets of an L x L torus into shells that are equal under the lattice symmetries.

    Returns the kept shells, pair_id[i, j] (shell of the offset j - i, or len(shells) for offsets
    that are not kept, including i == j) and one_hot[d, shell] for each offset d.
    """
    N = L * L
    offsets = []
    for k in range(N):
        dx, dy = divmod(k, L)
        offsets.append(tuple(sorted((min(dx, L - dx), min(dy, L - dy)), reverse=True)))
    shells = sorted({o for o in offsets if keep(*o)}, key=lambda o: (o[0] ** 2 + o[1] ** 2, o))
    index = {o: k for k, o in enumerate(shells)}
    shell_id = torch.tensor([index.get(o, len(shells)) for o in offsets])

    x, y = torch.arange(N) // L, torch.arange(N) % L
    dx, dy = (x[None] - x[:, None]) % L, (y[None] - y[:, None]) % L
    pair_id = shell_id[dx * L + dy]
    one_hot = F.one_hot(shell_id, len(shells) + 1)[:, :len(shells)].float()
    return shells, index, pair_id, one_hot


class Jastrow(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.N = cfg.L ** 2

        def keep(a, b):
            if a == 0:
                return False
            return {
                'full': True,
                'nn': (a, b) == (1, 0),
                'cut': a <= cfg.pair_range,
                'cross': b == 0,
            }[cfg.v_range]

        self.shells, index, pair_id, one_hot = symmetry_shells(cfg.L, keep)
        n_v = len(self.shells)
        self.register_buffer('pair_id', pair_id, persistent=False)
        self.register_buffer('one_hot', one_hot, persistent=False)

        # v = theta * scale, so every theta has a log-derivative of similar size in SPRING
        count = self.one_hot.sum(0)
        scale = (2.0 / count).sqrt() if cfg.scale_v else torch.ones(n_v)
        self.register_buffer('scale', scale, persistent=False)

        theta = torch.zeros(n_v)
        theta[index[(1, 0)]] = cfg.J / (4 * cfg.h) / scale[index[(1, 0)]]
        self.theta = nn.Parameter(theta)

    def v(self):
        return self.theta * self.scale

    def matrix(self):
        v = self.v()
        return torch.cat([v, v.new_zeros(1)])[self.pair_id]

    def log_derivatives(self, corr):
        return 0.5 * self.N * (corr @ self.one_hot) * self.scale


class FeatureJastrow(nn.Module):
    """B = sum_{p in even, odd} 1/2 sum_{i != j} sum_{a,b} W^p_ab(r_ij) f^p_a(i) f^p_b(j).

    g(i) = U^T a(i) for +s and -s;  f_even = (g(s) + g(-s)) / 2,  f_odd = (g(s) - g(-s)) / 2.
    With tied weights (W^even = W^odd) this equals 1/2 [B_g(s) + B_g(-s)], the M3F form.
    Arrays carry a parity axis of size 2: index 0 even, 1 odd.
    """

    def __init__(self, cfg):
        super().__init__()
        L, K, C = cfg.L, cfg.feat, cfg.channels
        self.L, self.K = L, K

        keep = {
            'full': lambda a, b: a > 0,
            'far': lambda a, b: a > cfg.pair_range,
        }[cfg.feat_range]
        self.shells, _, pair_id, one_hot = symmetry_shells(L, keep)
        n_v = len(self.shells)
        if n_v == 0:
            raise ValueError(f'feat_range={cfg.feat_range!r} keeps no distance at L={L}, n={cfg.n}')
        self.register_buffer('pair_id', pair_id, persistent=False)
        self.register_buffer('one_hot', one_hot, persistent=False)
        self.register_buffer('scale', (2.0 / one_hot.sum(0)).sqrt(), persistent=False)

        # one weight per unordered channel pair (a <= b) and shell; W_ab = W_ba
        pairs = [(a, b) for a in range(K) for b in range(a, K)]
        pair_of_ab = torch.zeros(K, K, dtype=torch.long)
        for p, (a, b) in enumerate(pairs):
            pair_of_ab[a, b] = pair_of_ab[b, a] = p
        self.register_buffer('pair_of_ab', pair_of_ab, persistent=False)

        g = torch.Generator().manual_seed(cfg.seed + 20_000)
        # U must start nonzero: with U = 0 and W = 0 both gradients vanish
        self.U = nn.Parameter(torch.randn(C, K, generator=g) / C ** 0.5)
        # theta: even weights, or both parities when tied (same name as in M3F checkpoints)
        self.theta = nn.Parameter(torch.zeros(len(pairs), n_v))
        self.theta_odd = nn.Parameter(torch.zeros(len(pairs), n_v)) if cfg.feat_split else None

    def W(self):
        even = self.theta[self.pair_of_ab] * self.scale                   # (K, K, n_v)
        odd = even if self.theta_odd is None else self.theta_odd[self.pair_of_ab] * self.scale
        return torch.stack([even, odd])                                   # (2, K, K, n_v)

    @staticmethod
    def parity(g):
        # rows of g: +s copies first, then -s copies -> (B, 2, ...) with even and odd parts
        plus, minus = g.chunk(2)
        return 0.5 * torch.stack([plus + minus, plus - minus], dim=1)

    def forward(self, a):
        # a: (2B, C, L, L) activations for +s then -s -> B for each of the B configurations
        f = self.parity(torch.einsum('bchw,ck->bkhw', a, self.U))         # (B, 2, K, L, L)
        spec = torch.fft.rfft2(f)
        # cross[b, p, k, k', d] = sum_i f^p_k(i) f^p_k'(i + d)
        cross = torch.fft.irfft2(spec.conj().unsqueeze(3) * spec.unsqueeze(2), s=(self.L, self.L))
        P = cross.flatten(4) @ self.one_hot                               # (B, 2, K, K, n_v)
        return 0.5 * (P * self.W()).sum((1, 2, 3, 4))

    # ---- pieces for single-flip updates --------------------------------------------------

    def matrices(self, patch0):
        """W as a (2, K, K, N, N) matrix, and its block on one ResNet output patch.

        The block is the same for every site by translation symmetry.
        """
        W = self.W()
        W = torch.cat([W, W.new_zeros(2, self.K, self.K, 1)], dim=-1)
        Wmat = W[..., self.pair_id]
        return Wmat, Wmat[:, :, :, patch0][..., patch0]

    def field(self, h_last, Wmat):
        # h_last: (2B, C, N) last-layer pre-activations -> F^p_a(i) = sum_{b,j} W^p_ab(i, j) f^p_b(j)
        f = self.parity(torch.einsum('bcn,ck->bkn', F.gelu(h_last), self.U))   # (B, 2, K, N)
        return torch.einsum('pabij,npbj->npai', Wmat, f)

    def flip_delta(self, da, fld, patch_idx, Wpatch):
        """Change of B when one site is flipped.

        da: (2B*M, C, p, p) activation change on the output patch of each flipped site, +s rows first
        fld: (B, 2, K, N) feature field;  patch_idx: (M, p*p) sites of each patch
        dB = sum_patch df . F + 1/2 df^T W_patch df, summed over both parities;  returns (B*M,)
        """
        df = self.parity(torch.einsum('nchw,ck->nkhw', da, self.U).flatten(2))  # (B*M, 2, K, P)
        nb, M = fld.shape[0], patch_idx.shape[0]
        f_patch = fld[..., patch_idx].permute(0, 3, 1, 2, 4).reshape(nb * M, 2, self.K, -1)
        inner = torch.einsum('pabij,npbj->npai', Wpatch, df)
        return (df * (f_patch + 0.5 * inner)).sum((1, 2, 3)), df

    def field_change(self, Wmat, patch_sites, df):
        # change of F after the flips with feature changes df (B, 2, K, P) on patch_sites (P,)
        return torch.einsum('pabjt,npbt->npaj', Wmat[..., patch_sites], df)


# ==========================================================================
# 3. ResNet with local flip updates, and the full ansatz
# ==========================================================================

def resize(d, p):
    q = d.shape[-1]
    if p == q:
        return d
    lo = p // 2 - q // 2
    hi = p - q - lo
    return F.pad(d, (lo, hi, lo, hi))


class SpinResNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        L, C = cfg.L, cfg.channels
        self.L, self.C = L, C
        n_conv = 2 * cfg.n + (1 if cfg.lift == 3 else 0)

        g = torch.Generator().manual_seed(cfg.seed)
        kernels = [torch.randn(C, 1, 3, 3, generator=g) / 3]
        kernels += [torch.randn(C, C, 3, 3, generator=g) / (9 * C) ** 0.5 for _ in range(n_conv - 1)]
        g = torch.Generator().manual_seed(cfg.seed + 10_000)
        self.kernels = nn.ParameterList([nn.Parameter(k) for k in kernels])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(C)) for _ in range(n_conv)])
        self.lift_w = nn.Parameter(torch.randn(C, generator=g)) if cfg.lift == 1 else None
        self.mix = nn.Parameter(cfg.mix_scale * torch.randn(C, generator=g) / C ** 0.5)

        self.sizes = [min(2 * k + 3, L) for k in range(n_conv)]
        x, y = torch.arange(L * L) // L, torch.arange(L * L) % L
        for p in set(self.sizes):
            d = torch.arange(p) - p // 2
            row = (x[:, None] + d.repeat_interleave(p)) % L
            col = (y[:, None] + d.repeat(p)) % L
            self.register_buffer(f'patch_{p}', row * L + col, persistent=False)

    def patch(self, k):
        return getattr(self, f'patch_{self.sizes[k]}')

    def has_skip(self, k):
        return k > 0 and (len(self.sizes) - 1 - k) % 2 == 0

    def pre_activations(self, x):
        out = []
        for k, (K, b) in enumerate(zip(self.kernels, self.biases)):
            z = x if k == 0 else F.gelu(out[-1])
            z = F.conv2d(F.pad(z, (1, 1, 1, 1), mode='circular'), K, b)
            if self.has_skip(k):
                z = z + (x * self.lift_w.view(1, -1, 1, 1) if k == 1 else out[k - 2])
            out.append(z)
        return out

    def both_signs(self, s):
        return torch.cat([s, -s]).view(-1, 1, self.L, self.L)

    def activations(self, s):
        # gelu of the last layer for +s (first half of the rows) and -s (second half)
        return F.gelu(self.pre_activations(self.both_signs(s))[-1])

    def forward(self, s):
        plus, minus = (self.activations(s).sum((2, 3)) @ self.mix).chunk(2)
        return 0.5 * (plus + minus)

    def init_cache(self, s):
        return [z.flatten(2) for z in self.pre_activations(self.both_signs(s))]

    def activation_change(self, z, dz, sites, k):
        old = z[:, :, self.patch(k)[sites]].permute(0, 2, 1, 3).reshape(dz.shape)
        return F.gelu(old + dz) - F.gelu(old)

    def flip_deltas(self, cache, s_sites, sites):
        # s_sites: (2B, M) values of +s and -s at the M sites, each flipped on its own
        # returns the change of R, the pre-activation changes of every layer and the
        # activation change of the last layer (2B*M, C, p, p)
        ds = (-2 * s_sites).reshape(-1, 1, 1, 1)
        deltas = []
        for k, K in enumerate(self.kernels):
            if k == 0:
                # response of conv2d (a cross-correlation) to one changed input is the mirrored kernel
                deltas.append(ds * K.flip(-1, -2).transpose(0, 1))
                continue
            p = self.sizes[k]
            d = resize(self.activation_change(cache[k - 1], deltas[-1], sites, k - 1), p)
            if p == self.L:
                d = F.conv2d(F.pad(d, (1, 1, 1, 1), mode='circular'), K)
            else:
                d = F.conv2d(d, K, padding=1)
            if self.has_skip(k):
                skip = ds * self.lift_w.view(1, -1, 1, 1) if k == 1 else deltas[k - 2]
                d = d + resize(skip, p)
            deltas.append(d)
        da = self.activation_change(cache[-1], deltas[-1], sites, len(deltas) - 1)
        plus, minus = (da.sum((2, 3)) @ self.mix).view(s_sites.shape).chunk(2)
        return 0.5 * (plus + minus), deltas, da


class Ansatz(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.L, self.N = cfg.L, cfg.L ** 2
        # registration order fixes the parameter order: jastrow, net, feat
        self.jastrow = Jastrow(cfg) if cfg.spin_jastrow else None
        self.net = SpinResNet(cfg) if cfg.n > 0 else None
        self.feat = FeatureJastrow(cfg) if cfg.feat > 0 else None
        if self.net is None and (self.feat is not None or self.jastrow is None):
            raise ValueError('without the ResNet (n = 0) only the spin Jastrow is possible')

    def forward(self, s, neural_only=False):
        out = 0.0
        if self.jastrow is not None and not neural_only:
            out = 0.5 * ((s @ self.jastrow.matrix()) * s).sum(1)
        if self.net is None:
            return out
        a = self.net.activations(s)
        plus, minus = (a.sum((2, 3)) @ self.net.mix).chunk(2)
        out = out + 0.5 * (plus + minus)
        if self.feat is not None:
            out = out + self.feat(a)
        return out

    def spin_matrix(self):
        return None if self.jastrow is None else self.jastrow.matrix()

    def feat_matrices(self):
        return self.feat.matrices(self.net.patch(-1)[0])

    def flip_log_ratios(self, s, sites=None, V=None, mats=None):
        sites = torch.arange(self.N, device=s.device) if sites is None else sites
        si = s[:, sites]
        out = torch.zeros_like(si)
        if self.jastrow is not None:
            V = self.jastrow.matrix() if V is None else V
            out = out - 2 * si * (s @ V[:, sites])
        if self.net is not None:
            cache = self.net.init_cache(s)
            d_net, _, da = self.net.flip_deltas(cache, torch.cat([si, -si]), sites)
            out = out + d_net
            if self.feat is not None:
                Wmat, Wpatch = self.feat_matrices() if mats is None else mats
                fld = self.feat.field(cache[-1], Wmat)
                d_feat, _ = self.feat.flip_delta(da, fld, self.net.patch(-1)[sites], Wpatch)
                out = out + d_feat.view(len(s), -1)
        return out


def log_jacobian(model, s, corr, chunk):
    O = [] if model.jastrow is None else [model.jastrow.log_derivatives(corr)]
    if model.net is not None:
        # every parameter except the spin Jastrow, in model.parameters() order
        params = {k: p.detach() for k, p in model.named_parameters() if not k.startswith('jastrow.')}
        per_sample = vmap(
            grad(lambda p, x: functional_call(model, p, (x[None],), {'neural_only': True})[0]),
            in_dims=(None, 0), chunk_size=chunk,
        )(params, s)
        O += [per_sample[k].flatten(1) for k in params]
    return torch.cat(O, dim=1)


def warm_start(model, cfg):
    """Load matching parameters from cfg.init_from; new ones keep their start values.

    Parameters this model does not have (e.g. the spin Jastrow) are dropped. Tied M3F feature
    weights are copied to both parities. Returns the saved Monte Carlo chains when the source
    has them in the right shape.
    """
    if not cfg.init_from:
        return None
    path = Path(cfg.init_from)
    if path.is_dir():
        path = path / 'checkpoint.pt' if (path / 'checkpoint.pt').exists() else path / 'model_params.pt'
    src = torch.load(path, map_location='cpu', weights_only=False)
    state = dict(src['model'] if 'model' in src else src)
    own = model.state_dict().keys()
    if 'feat.theta' in state and 'feat.theta_odd' not in state and 'feat.theta_odd' in own:
        state['feat.theta_odd'] = state['feat.theta'].clone()
    dropped = [k for k in state if k not in own]
    missing, _ = model.load_state_dict({k: x for k, x in state.items() if k in own}, strict=False)
    print(f'warm start from {path}; starting fresh: {missing or "nothing"}; not used: {dropped or "nothing"}')
    s = src.get('s') if 'model' in src else None
    if s is not None and tuple(s.shape) == (cfg.chains, model.N):
        return s
    return None


# ==========================================================================
# 4. Sampler, local energy and observables
# ==========================================================================

class Sampler:
    def __init__(self, model, cfg, s=None):
        self.model, self.N = model, model.N
        p = next(model.parameters())
        if s is None:
            s = 2 * torch.randint(0, 2, (cfg.chains, self.N), device=p.device) - 1
        self.s = s.to(p.device, p.dtype, copy=True)
        # compiled code is cached per function, so clear it or later models hit the recompile limit
        torch.compiler.reset()
        self.step = torch.compile(self._step) if cfg.compile else self._step
        self.acceptance = torch.zeros(len(self.s), device=p.device)

    def _step(self, s, field, cache, ffield, V, Wmat, Wpatch, site, log_u):
        net, feat = self.model.net, self.model.feat
        si = s[:, site]
        d_log = torch.zeros_like(si) if field is None else -2 * si * field[:, site]
        if net is not None:
            d_net, deltas, da = net.flip_deltas(cache, torch.cat([si, -si]), site)
            d_log = d_log + d_net
            if feat is not None:
                patch = net.patch(-1)[site]
                d_feat, df = feat.flip_delta(da, ffield, patch, Wpatch)
                d_log = d_log + d_feat.view(s.shape[0], -1)
        accept = log_u < 2 * d_log[:, 0]
        a = accept.to(s.dtype)[:, None]

        if field is not None:
            field.add_(-2 * si * a * V[site])
        if net is not None:
            a2 = torch.cat([a, a])[:, :, None]
            for k, (z, dz) in enumerate(zip(cache, deltas)):
                z.index_add_(2, net.patch(k)[site[0]], dz.flatten(2) * a2)
            if feat is not None:
                ffield.add_(feat.field_change(Wmat, patch[0], df * a.view(-1, 1, 1, 1)))
        s.index_add_(1, site, -2 * si * a)
        return accept

    @torch.no_grad()
    def sweep(self, n_sweeps):
        s, net, feat = self.s, self.model.net, self.model.feat
        V = self.model.spin_matrix()
        Wmat, Wpatch = self.model.feat_matrices() if feat is not None else (None, None)
        accepted = torch.zeros_like(self.acceptance)
        for _ in range(n_sweeps):
            # rebuilding once per sweep stops float32 rounding from accumulating
            self.field = None if V is None else s @ V
            self.cache = [] if net is None else net.init_cache(s)
            self.ffield = None if feat is None else feat.field(self.cache[-1], Wmat)
            # all chains visit the same site at each step, so patches need only one index list
            order = torch.randperm(self.N, device=s.device)
            log_u = torch.rand(self.N, len(s), device=s.device, dtype=s.dtype).log_()
            for t in range(self.N):
                accepted += self.step(s, self.field, self.cache, self.ffield, V, Wmat, Wpatch,
                                      order[t:t + 1], log_u[t])
        self.acceptance = accepted / (n_sweeps * self.N)
        return s


def bond_sum(s, L):
    g = s.view(-1, L, L)
    return (g * (torch.roll(g, -1, 1) + torch.roll(g, -1, 2))).sum((1, 2))


@torch.no_grad()
def local_energy(model, s, cfg):
    V = model.spin_matrix()
    mats = model.feat_matrices() if model.feat is not None else None
    batch = max(1, cfg.flip_chunk // (2 * model.N))
    flips = torch.cat([model.flip_log_ratios(c, V=V, mats=mats).double().exp().sum(1)
                       for c in s.split(batch)])
    return -cfg.J * bond_sum(s, model.L).double() - cfg.h * flips


def observable_names(L):
    r = range(1, L // 2 + 1)
    return [f'C_axis_{k}' for k in r] + [f'C_diag_{k}' for k in r] + ['m2', 'm4', 'S_qmin']


@torch.no_grad()
def observables(s, L):
    N = L * L
    power = torch.fft.rfft2(s.view(-1, L, L)).abs() ** 2
    corr = torch.fft.irfft2(power, s=(L, L)) / N
    r = torch.arange(1, L // 2 + 1, device=s.device)
    axis = 0.5 * (corr[:, r, 0] + corr[:, 0, r])
    diag = 0.5 * (corr[:, r, r] + corr[:, r, L - r])
    m2 = s.mean(1, keepdim=True) ** 2
    s_q = 0.5 * (power[:, 1, 0] + power[:, 0, 1])[:, None] / N
    return corr.flatten(1), torch.cat([axis, diag, m2, m2 ** 2, s_q], dim=1).double()


@torch.no_grad()
def effective_coupling(model, s):
    # pair coupling learned by the whole ansatz, between site 0 and sites (r, 0) and (r, r)
    L = model.L
    r = torch.arange(1, L // 2 + 1, device=s.device)
    sites = torch.cat([r * L, r * L + r])
    flipped = s.clone()
    flipped[:, 0] *= -1
    change = model.flip_log_ratios(flipped, sites) - model.flip_log_ratios(s, sites)
    j = (s[:, :1] * s[:, sites] * change / 4).double().mean(0).tolist()
    names = [f'Jeff_axis_{k}' for k in r.tolist()] + [f'Jeff_diag_{k}' for k in r.tolist()]
    return dict(zip(names, j))


# ==========================================================================
# 5. SPRING
# ==========================================================================

@torch.no_grad()
def spring_direction(O, e_loc, phi, mu, damping, want_spectrum=False):
    n, P = O.shape
    O = O.double()
    O = (O - O.mean(0)) / n ** 0.5
    eps = (e_loc - e_loc.mean()) / n ** 0.5 - mu * (O @ phi)

    # (O^T O + d)^-1 O^T = O^T (O O^T + d)^-1, so solve whichever system is smaller
    primal = P <= n
    A = O.T @ O if primal else O @ O.T
    spectrum = {}
    if want_spectrum:
        eig = torch.linalg.eigvalsh(A)
        spectrum = {
            'eig_max': eig[-1].item(),
            'eig_min': eig[0].item(),
            'n_above_damping': int((eig > damping).sum()),
        }
    A.diagonal().add_(damping)
    chol = torch.linalg.cholesky(A)
    if primal:
        x = torch.cholesky_solve((O.T @ eps)[:, None], chol)[:, 0]
    else:
        x = O.T @ torch.cholesky_solve(eps[:, None], chol)[:, 0]
    return mu * phi + x, spectrum


def clock():
    if DEVICE == 'cuda':
        torch.cuda.synchronize()
    return time.perf_counter()


# ==========================================================================
# 6. Checkpoint + CSV helpers
# ==========================================================================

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


def save_checkpoint(run_dir, cfg, snapshot, rows):
    rows = rows[:snapshot['next_iter']]
    path = run_dir / 'checkpoint.pt'
    tmp = f'{path}.tmp'
    torch.save({
        **snapshot,
        'cfg': asdict(cfg),
        'rows': rows,
        'rng_cpu': torch.get_rng_state(),
        'rng_cuda': torch.cuda.get_rng_state_all() if DEVICE == 'cuda' else None,
    }, tmp)
    os.replace(tmp, path)
    write_csv(rows, run_dir / 'train_log.csv')


class SigtermAsInterrupt:
    """Turn SIGTERM (vast.ai stop, docker stop, kill) into KeyboardInterrupt, so it saves like Ctrl-C."""

    def __enter__(self):
        def handler(signum, frame):
            raise KeyboardInterrupt(f'signal {signum}')
        self.old = signal.signal(signal.SIGTERM, handler)
        return self

    def __exit__(self, *exc):
        signal.signal(signal.SIGTERM, self.old)
        return False


# ==========================================================================
# 7. Training loop
# ==========================================================================

def train(cfg, run_dir, ckpt=None, log_every=20):
    torch.manual_seed(1000 + cfg.seed)
    model = Ansatz(cfg).to(DEVICE)
    # also on resume, so kernel_change is measured from the same starting point
    s = warm_start(model, cfg)
    params = list(model.parameters())
    n_params = sum(p.numel() for p in params)
    kernels = list(model.net.kernels)
    kernels_0 = [k.detach().clone() for k in kernels]
    names = observable_names(cfg.L)

    phi = torch.zeros(n_params, dtype=torch.float64, device=DEVICE)
    rows, start, wall = [], 0, 0.0
    if ckpt is not None:
        model.load_state_dict(ckpt['model'])
        phi, s, rows = ckpt['phi'].to(DEVICE), ckpt['s'], ckpt['rows']
        start, wall = ckpt['next_iter'], ckpt['wall']

    sampler = Sampler(model, cfg, s)
    n_feat = 0 if model.feat is None else sum(p.numel() for p in model.feat.parameters())
    n_spin = 0 if model.jastrow is None else len(model.jastrow.shells)
    print(f'{run_dir.name}: {n_params} parameters, {n_spin} in v(r), '
          f'{n_feat} in the feature Jastrow, iterations {start} to {cfg.iters}')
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
        }

    snapshot = take_snapshot(start)
    error = None
    try:
        with SigtermAsInterrupt():
            for it in range(start, cfg.iters):
                frac = it / max(cfg.iters - 1, 1)
                damping = cfg.damping[0] * (cfg.damping[1] / cfg.damping[0]) ** frac
                full_diag = it % cfg.diag_every == 0

                t0 = clock()
                s = sampler.sweep(cfg.sweeps)
                t1 = clock()
                e_loc = local_energy(model, s, cfg)
                t2 = clock()
                corr, obs = observables(s, cfg.L)
                O = log_jacobian(model, s, corr, cfg.grad_chunk).detach()
                t3 = clock()
                j_eff = effective_coupling(model, s) if full_diag else {}
                t4 = clock()
                phi, spectrum = spring_direction(O, e_loc, phi, cfg.mu, damping, full_diag)
                step_norm = phi.norm().item()
                if not math.isfinite(step_norm):
                    raise FloatingPointError(f'non-finite SPRING step at iteration {it}')
                update = -cfg.lr * min(1.0, cfg.max_step / max(step_norm, 1e-12)) * phi
                v_now = [] if model.jastrow is None else model.jastrow.v().detach().tolist()
                with torch.no_grad():
                    for p, u in zip(params, update.split([p.numel() for p in params])):
                        p.add_(u.view_as(p).to(p.dtype))
                t5 = clock()
                wall += (t3 - t0) + (t5 - t4)

                with torch.no_grad():
                    moved = sum(((k - k0) ** 2).sum() for k, k0 in zip(kernels, kernels_0))
                    size = sum((k0 ** 2).sum() for k0 in kernels_0)
                    kernel_change = float((moved / size) ** 0.5)
                    feat_diag = {} if model.feat is None else {
                        'W_even_norm': float(model.feat.W()[0].norm()),
                        'W_odd_norm': float(model.feat.W()[1].norm()),
                        'U_norm': float(model.feat.U.norm()),
                    }
                mean_obs = dict(zip(names, obs.mean(0).tolist()))
                acc = sampler.acceptance
                row = {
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
                    **feat_diag,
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
                    **({} if model.jastrow is None else
                       {f'v_{a}_{b}': x for (a, b), x in zip(model.jastrow.shells, v_now)}),
                }
                rows.append(row)
                snapshot = take_snapshot(it + 1)

                if it % log_every == 0:
                    r = cfg.L // 2
                    print(f'{it:5d} | E/N {row["E_site"]:.7f} +- {row["E_site_err"]:.1e} | '
                          f'var/N {row["E_var_site"]:.2e} | C({r},0) {row[f"C_axis_{r}"]:.4f} | '
                          f'binder {row["binder"]:.3f} | acc {row["acc"]:.2f} | step {step_norm:.2f} | '
                          f'{t5 - t0:.2f} s')
                if (it + 1) % cfg.save_every == 0:
                    save_checkpoint(run_dir, cfg, snapshot, rows)
    except KeyboardInterrupt:
        print(f'stopped after {snapshot["next_iter"]} iterations')
    except Exception as e:      # out of memory, failed solve, ...: save first, then re-raise
        print(f'{type(e).__name__}: saving the last completed iteration before stopping')
        error = e

    # a second Ctrl-C must not interrupt the final save
    old = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        save_checkpoint(run_dir, cfg, snapshot, rows)
        torch.save(snapshot['model'], run_dir / 'model_params.pt')
    finally:
        signal.signal(signal.SIGINT, old)
    if error is not None:
        raise error

    if snapshot['next_iter'] < cfg.iters:
        print(f'resume with: python -u {Path(__file__).name} --resume {run_dir}')
    else:
        print(f'finished, results in {run_dir}')


# ==========================================================================
# 8. Self-test (--check): fast updates against full forward passes, sampler against |psi|^2
# ==========================================================================

@torch.no_grad()
def self_check(cfg, n_test=16, rounds=10):
    torch.manual_seed(1000 + cfg.seed)
    model = Ansatz(cfg).to(DEVICE)
    s_init = warm_start(model, cfg)
    if model.feat is not None and not bool(model.feat.W().abs().max() > 0):
        model.feat.theta.normal_(0, 0.05)
        if model.feat.theta_odd is not None:
            model.feat.theta_odd.normal_(0, 0.05)
        print('feature weights are all zero, so they are set to random values to test that path')
    N, results = model.N, []

    def report(name, value, limit):
        ok = value <= limit
        results.append(ok)
        print(f'{"PASS" if ok else "FAIL"}  {name}: {value:.2e} (limit {limit:.0e})')

    # 1. one-flip log-ratios and local energy against full forward passes
    s = (2 * torch.randint(0, 2, (n_test, N), device=DEVICE) - 1).double()
    md = copy.deepcopy(model).double()
    flipped = s[:, None].repeat(1, N, 1)
    i = torch.arange(N, device=DEVICE)
    flipped[:, i, i] = -flipped[:, i, i]
    exact = md(flipped.reshape(-1, N)).view(n_test, N) - md(s)[:, None]
    report('flip log-ratios, float64', (md.flip_log_ratios(s) - exact).abs().max().item(), 1e-9)
    report('flip log-ratios, float32', (model.flip_log_ratios(s.float()) - exact).abs().max().item(), 1e-3)
    e_exact = -cfg.J * bond_sum(s, cfg.L) - cfg.h * exact.exp().sum(1)
    e_fast = local_energy(model, s.float(), cfg)
    report('local energy, relative error, float32', ((e_fast - e_exact).abs() / e_exact.abs()).max().item(), 1e-5)

    # 2. incremental sampler state against a fresh rebuild after a sweep
    sampler = Sampler(model, cfg, s_init)
    sampler.sweep(2)
    st = sampler.s
    if model.jastrow is not None:
        report('sampler Jastrow field', (sampler.field - st @ model.jastrow.matrix()).abs().max().item(), 1e-3)
    if model.net is not None:
        fresh = model.net.init_cache(st)
        report('sampler ResNet cache', max((a - b).abs().max().item() for a, b in zip(sampler.cache, fresh)), 1e-3)
        if model.feat is not None:
            fld = model.feat.field(fresh[-1], model.feat_matrices()[0])
            report('sampler feature field', (sampler.ffield - fld).abs().max().item(), 1e-3)

    # 3. sampler draws from |psi|^2: then the mean of |psi(s with i flipped)/psi(s)|^2 is exactly 1
    sampler.sweep(cfg.burn)
    batch = max(1, cfg.flip_chunk // (2 * N))
    means = []
    for _ in range(rounds):
        st = sampler.sweep(cfg.sweeps)
        means.append(torch.cat([(2 * model.flip_log_ratios(c).double()).exp().mean(1)
                                for c in st.split(batch)]))
    means = torch.cat(means)
    avg, err = means.mean().item(), means.std().item() / len(means) ** 0.5
    print(f'      mean squared flip ratio {avg:.5f} +- {err:.5f} (must be 1)')
    report('sampler |psi|^2 test, distance from 1 in standard errors', abs(avg - 1) / err, 4.0)

    print('all checks passed' if all(results) else 'SOME CHECKS FAILED')
    return all(results)


# ==========================================================================
# 9. Command line
# ==========================================================================

def build_parser():
    p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    p.add_argument('--out_dir', default='runs', help='parent folder for run directories')
    p.add_argument('--run_name', default=None, help='run directory name')
    p.add_argument('--resume', default=None, help='run directory to continue from')
    p.add_argument('--check', action='store_true', help='run the self-test and exit')
    # default=None marks "not given", so a resumed run keeps its saved settings
    for f in fields(Config):
        if f.name in FIXED:
            continue
        if isinstance(f.default, bool):
            kind = dict(action=argparse.BooleanOptionalAction)
        elif isinstance(f.default, tuple):
            kind = dict(type=float, nargs=2, metavar=('START', 'END'))
        else:
            kind = dict(type=type(f.default))
        p.add_argument(f'--{f.name}', default=None, help=f'default: {f.default}', **kind)
    return p


def main():
    args = build_parser().parse_args()
    given = {f.name: getattr(args, f.name) for f in fields(Config) if getattr(args, f.name, None) is not None}
    if 'damping' in given:
        given['damping'] = tuple(given['damping'])

    if args.check:
        cfg = Config(**given)
        print(torch.__version__, DEVICE, torch.cuda.get_device_name() if DEVICE == 'cuda' else '')
        print(cfg)
        sys.exit(0 if self_check(cfg) else 1)

    ckpt = None
    if args.resume:
        run_dir = Path(args.resume)
        if not (run_dir / 'checkpoint.pt').exists():
            sys.exit(f'no checkpoint.pt in {run_dir}')
        ckpt = torch.load(run_dir / 'checkpoint.pt', map_location='cpu', weights_only=False)
        saved = {**LEGACY, **ckpt['cfg']}
        changed = sorted(k for k, x in given.items() if x != saved[k] and k not in RESUMABLE)
        if changed:
            sys.exit(f'the saved run used different settings for {changed}; start a new run instead')
        cfg = Config(**{**saved, **given})
        if ckpt['next_iter'] >= cfg.iters:
            sys.exit(f'already finished ({ckpt["next_iter"]} iterations); pass a larger --iters to continue')
    else:
        cfg = Config(**given)
        stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        tag = ('M3' if cfg.spin_jastrow else 'M') + ('F' if cfg.feat > 0 else '')
        run_dir = Path(args.out_dir) / (args.run_name or f'{tag}_L{cfg.L}_h{cfg.h:g}_s{cfg.seed}_{stamp}')
        if (run_dir / 'checkpoint.pt').exists():
            sys.exit(f'{run_dir} already has a checkpoint: use --resume {run_dir} or another --run_name')
        run_dir.mkdir(parents=True, exist_ok=True)

    print(torch.__version__, DEVICE, torch.cuda.get_device_name() if DEVICE == 'cuda' else '')
    print(cfg)
    train(cfg, run_dir, ckpt)


if __name__ == '__main__':
    main()