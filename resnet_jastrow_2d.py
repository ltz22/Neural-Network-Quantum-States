# -*- coding: utf-8 -*-
"""
Shallow 2D ResNet + long-range Jastrow (model M3) for the square-lattice TFIM.

H = -J sum_<ij> Z_i Z_j - h sum_i X_i, periodic L x L lattice.

ln psi(s) = 1/2 sum_i [R_i(s) + R_i(-s)] + 1/2 sum_{i != j} v(r_ij) s_i s_j

Network, sampler and SPRING are copied unchanged from resnet_jastrow_2d.ipynb.

Everything a run produces goes to <out_dir>/<run_name>/:
  checkpoint.pt     everything needed to resume; written every --save_every
                    iterations and on Ctrl-C, SIGTERM or a crash
  train_log.csv     one row per iteration
  model_params.pt   plain state_dict

Usage:
  python -u resnet_jastrow_2d.py --out_dir /workspace/runs --run_name M3_L16
  python -u resnet_jastrow_2d.py --resume /workspace/runs/M3_L16
"""

import argparse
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
    h: float = 3.20
    J: float = 1.0
    seed: int = 0

    n: int = 1                  # residual blocks, two conv layers each
    channels: int = 8
    lift: int = 1
    v_range: str = 'full'
    mix_scale: float = 0.1
    scale_v: bool = True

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


FIXED = {'lift', 'v_range'}     # these define M3
# the only settings that may change when a run is resumed
RESUMABLE = {'iters', 'save_every', 'diag_every', 'compile', 'flip_chunk', 'grad_chunk'}


# ==========================================================================
# 2. Jastrow factor: one weight per symmetry-distinct offset
# ==========================================================================

class Jastrow(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        L, N = cfg.L, cfg.L ** 2
        self.N = N

        def keep(a, b):
            if a == 0:
                return False
            return {
                'full': True,
                'nn': (a, b) == (1, 0),
                'cut': a <= cfg.pair_range,
                'cross': b == 0,
            }[cfg.v_range]

        offsets = []
        for k in range(N):
            dx, dy = divmod(k, L)
            offsets.append(tuple(sorted((min(dx, L - dx), min(dy, L - dy)), reverse=True)))
        self.shells = sorted({o for o in offsets if keep(*o)}, key=lambda o: (o[0] ** 2 + o[1] ** 2, o))
        n_v = len(self.shells)
        index = {o: k for k, o in enumerate(self.shells)}
        shell_id = torch.tensor([index.get(o, n_v) for o in offsets])

        x, y = torch.arange(N) // L, torch.arange(N) % L
        dx, dy = (x[None] - x[:, None]) % L, (y[None] - y[:, None]) % L
        self.register_buffer('pair_id', shell_id[dx * L + dy], persistent=False)
        self.register_buffer('one_hot', F.one_hot(shell_id, n_v + 1)[:, :n_v].float(), persistent=False)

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

    def forward(self, s):
        h = self.pre_activations(self.both_signs(s))[-1]
        plus, minus = (F.gelu(h).sum((2, 3)) @ self.mix).chunk(2)
        return 0.5 * (plus + minus)

    def init_cache(self, s):
        return [z.flatten(2) for z in self.pre_activations(self.both_signs(s))]

    def activation_change(self, z, dz, sites, k):
        old = z[:, :, self.patch(k)[sites]].permute(0, 2, 1, 3).reshape(dz.shape)
        return F.gelu(old + dz) - F.gelu(old)

    def flip_deltas(self, cache, s_sites, sites):
        # s_sites: (2B, M) values of +s and -s at the M sites, each flipped on its own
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
        dR = self.activation_change(cache[-1], deltas[-1], sites, len(deltas) - 1).sum((2, 3)) @ self.mix
        plus, minus = dR.view(s_sites.shape).chunk(2)
        return 0.5 * (plus + minus), deltas


class Ansatz(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.L, self.N = cfg.L, cfg.L ** 2
        self.jastrow = Jastrow(cfg)
        self.net = SpinResNet(cfg) if cfg.n > 0 else None

    def forward(self, s):
        out = 0.5 * ((s @ self.jastrow.matrix()) * s).sum(1)
        return out if self.net is None else out + self.net(s)

    def flip_log_ratios(self, s, sites=None, V=None):
        V = self.jastrow.matrix() if V is None else V
        sites = torch.arange(self.N, device=s.device) if sites is None else sites
        si = s[:, sites]
        out = -2 * si * (s @ V[:, sites])
        if self.net is not None:
            out = out + self.net.flip_deltas(self.net.init_cache(s), torch.cat([si, -si]), sites)[0]
        return out


def log_jacobian(model, s, corr, chunk):
    O = [model.jastrow.log_derivatives(corr)]
    if model.net is not None:
        params = {k: p.detach() for k, p in model.net.named_parameters()}
        per_sample = vmap(
            grad(lambda p, x: functional_call(model.net, p, (x[None],))[0]),
            in_dims=(None, 0), chunk_size=chunk,
        )(params, s)
        O += [per_sample[k].flatten(1) for k in params]
    return torch.cat(O, dim=1)


# ==========================================================================
# 4. Sampler, local energy and observables
# ==========================================================================

class Sampler:
    def __init__(self, model, cfg, s=None):
        self.model, self.N = model, model.N
        p = model.jastrow.theta
        if s is None:
            s = 2 * torch.randint(0, 2, (cfg.chains, self.N), device=p.device) - 1
        self.s = s.to(p.device, p.dtype, copy=True)
        # compiled code is cached per function, so clear it or later models hit the recompile limit
        torch.compiler.reset()
        self.step = torch.compile(self._step) if cfg.compile else self._step
        self.acceptance = torch.zeros(len(self.s), device=p.device)

    def _step(self, s, field, cache, V, site, log_u):
        net = self.model.net
        si = s[:, site]
        d_log = -2 * si * field[:, site]
        if net is not None:
            d_net, deltas = net.flip_deltas(cache, torch.cat([si, -si]), site)
            d_log = d_log + d_net
        accept = log_u < 2 * d_log[:, 0]
        a = accept.to(s.dtype)[:, None]

        field.add_(-2 * si * a * V[site])
        if net is not None:
            a2 = torch.cat([a, a])[:, :, None]
            for k, (z, dz) in enumerate(zip(cache, deltas)):
                z.index_add_(2, net.patch(k)[site[0]], dz.flatten(2) * a2)
        s.index_add_(1, site, -2 * si * a)
        return accept

    @torch.no_grad()
    def sweep(self, n_sweeps):
        s, net = self.s, self.model.net
        V = self.model.jastrow.matrix()
        accepted = torch.zeros_like(self.acceptance)
        for _ in range(n_sweeps):
            # rebuilding once per sweep stops float32 rounding from accumulating
            self.field = s @ V
            self.cache = [] if net is None else net.init_cache(s)
            # all chains visit the same site at each step, so patches need only one index list
            order = torch.randperm(self.N, device=s.device)
            log_u = torch.rand(self.N, len(s), device=s.device, dtype=s.dtype).log_()
            for t in range(self.N):
                accepted += self.step(s, self.field, self.cache, V, order[t:t + 1], log_u[t])
        self.acceptance = accepted / (n_sweeps * self.N)
        return s


@torch.no_grad()
def local_energy(model, s, cfg):
    g = s.view(-1, model.L, model.L)
    bonds = (g * (torch.roll(g, -1, 1) + torch.roll(g, -1, 2))).sum((1, 2))
    V = model.jastrow.matrix()
    batch = max(1, cfg.flip_chunk // (2 * model.N))
    flips = torch.cat([model.flip_log_ratios(c, V=V).double().exp().sum(1) for c in s.split(batch)])
    return -cfg.J * bonds.double() - cfg.h * flips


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
    params = list(model.parameters())
    n_params = sum(p.numel() for p in params)
    kernels = list(model.net.kernels)
    kernels_0 = [k.detach().clone() for k in kernels]
    names = observable_names(cfg.L)

    phi = torch.zeros(n_params, dtype=torch.float64, device=DEVICE)
    rows, start, wall, s = [], 0, 0.0, None
    if ckpt is not None:
        model.load_state_dict(ckpt['model'])
        phi, s, rows = ckpt['phi'].to(DEVICE), ckpt['s'], ckpt['rows']
        start, wall = ckpt['next_iter'], ckpt['wall']

    sampler = Sampler(model, cfg, s)
    print(f'{run_dir.name}: {n_params} parameters, {len(model.jastrow.shells)} in v(r), '
          f'iterations {start} to {cfg.iters}')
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
                v_now = model.jastrow.v().detach().tolist()
                with torch.no_grad():
                    for p, u in zip(params, update.split([p.numel() for p in params])):
                        p.add_(u.view_as(p).to(p.dtype))
                t5 = clock()
                wall += (t3 - t0) + (t5 - t4)

                with torch.no_grad():
                    moved = sum(((k - k0) ** 2).sum() for k, k0 in zip(kernels, kernels_0))
                    size = sum((k0 ** 2).sum() for k0 in kernels_0)
                    kernel_change = float((moved / size) ** 0.5)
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
                    **{f'v_{a}_{b}': x for (a, b), x in zip(model.jastrow.shells, v_now)},
                }
                rows.append(row)
                snapshot = take_snapshot(it + 1)

                if it % log_every == 0:
                    r = cfg.L // 2
                    print(f'{it:5d} | E/N {row["E_site"]:.7f} +- {row["E_site_err"]:.1e} | '
                          f'var/N {row["E_var_site"]:.2e} | C({r},0) {row[f"C_axis_{r}"]:.4f} | '
                          f'm2 {row["m2"]:.4f} | acc {row["acc"]:.2f} | step {step_norm:.2f} | {t5 - t0:.2f} s')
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
# 8. Command line
# ==========================================================================

def build_parser():
    p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    p.add_argument('--out_dir', default='runs', help='parent folder for run directories')
    p.add_argument('--run_name', default=None, help='run directory name')
    p.add_argument('--resume', default=None, help='run directory to continue from')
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

    ckpt = None
    if args.resume:
        run_dir = Path(args.resume)
        if not (run_dir / 'checkpoint.pt').exists():
            sys.exit(f'no checkpoint.pt in {run_dir}')
        ckpt = torch.load(run_dir / 'checkpoint.pt', map_location='cpu', weights_only=False)
        changed = sorted(k for k, x in given.items() if x != ckpt['cfg'][k] and k not in RESUMABLE)
        if changed:
            sys.exit(f'the saved run used different settings for {changed}; start a new run instead')
        cfg = Config(**{**ckpt['cfg'], **given})
        if ckpt['next_iter'] >= cfg.iters:
            sys.exit(f'already finished ({ckpt["next_iter"]} iterations); pass a larger --iters to continue')
    else:
        cfg = Config(**given)
        stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        run_dir = Path(args.out_dir) / (args.run_name or f'M3_L{cfg.L}_h{cfg.h:g}_s{cfg.seed}_{stamp}')
        if (run_dir / 'checkpoint.pt').exists():
            sys.exit(f'{run_dir} already has a checkpoint: use --resume {run_dir} or another --run_name')
        run_dir.mkdir(parents=True, exist_ok=True)

    print(torch.__version__, DEVICE, torch.cuda.get_device_name() if DEVICE == 'cuda' else '')
    print(cfg)
    train(cfg, run_dir, ckpt)


if __name__ == '__main__':
    main()
