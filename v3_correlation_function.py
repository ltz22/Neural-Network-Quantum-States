# -*- coding: utf-8 -*-
"""
2D ResNet-CNN NQS with the ring-correlator first layer, for the 2D TFIM (v3).

Everything a run produces goes to <out_dir>/<run_name>/, exactly as in
original_network.py:
  checkpoint.pt     everything needed to resume; written every --ckpt_every
                    iterations and on Ctrl-C, SIGTERM or a crash
  train_log.csv     one row per iteration, including zz_r1 .. zz_r{L/2}
  model_params.pt   plain state_dict
  energy.png        E/site against iteration

Usage:
  python -u v3_correlation_function.py --out_dir /workspace/runs --run_name v3_L16
  python -u v3_correlation_function.py --resume /workspace/runs/v3_L16
"""

import os
import sys
import csv
import signal
import argparse
import datetime
import threading
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
from torch.func import functional_call, vmap, jacrev

IN_NOTEBOOK = "ipykernel" in sys.modules or "google.colab" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")   # headless (vast.ai / ssh): write the plot to a file
import matplotlib.pyplot as plt

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("high")   # overrides the matmul line above: TF32 on for fp32 matmuls (convs stay full fp32)



# ==========================================================================
# 1. Model: ring-correlator embedding + 2D ResNet-CNN neural quantum state
# ==========================================================================

class RingCorrelatorEmbed(nn.Module):
    """
    First layer of the network. Produces one channel per ring radius:

      - ring 1  : the raw spin configuration, passed straight through
                  (no correlator, no multiplication).
      - ring r  : (r = 2, 4, 8, ... up to floor(L/2)), a correlator feature
                  s_i * sum_p w_{r,p} * s_{i+offset_p}
                  where the sum runs over all sites p on the square ring
                  (Chebyshev distance r) around site i, and each ring
                  position p has its own learned weight w_{r,p}.
    """

    def __init__(self, L: int):
        super().__init__()

        max_r = L // 2
        radii = []

        r = 1
        while r < max_r:
            radii.append(r-1)
            r *= 2
        radii.append(max_r-1)
        self.radii = radii  # e.g. [1, 2, 4, 8] depending on L

        # Ring 1 is a raw passthrough -> no parameters.
        # Rings > 1 each get one learned weight per ring position.
        self.ring_weights = nn.ParameterDict()
        for r in self.radii:
            if r == 0:
                continue

            offs = [
                (dx, dy)
                for dx in range(-r, r + 1)
                for dy in range(-r, r + 1)
                if max(abs(dx), abs(dy)) == r
            ]

            w = torch.randn(len(offs)) * (1.0 / len(offs)) ** 0.5
            self.ring_weights[str(r)] = nn.Parameter(w)

            # flat positions of the ring inside the (2r+1)x(2r+1) kernel;
            # non-persistent buffer: follows .to(device) but is not in the state_dict
            K = 2 * r + 1
            flat_idx = torch.tensor(
                [(dx + r) * K + (dy + r) for (dx, dy) in offs],
                dtype=torch.long,
            )
            self.register_buffer(f"ring_idx_{r}", flat_idx, persistent=False)

    def _ring_kernel(self, r: int) -> torch.Tensor:
        """(1, 1, 2r+1, 2r+1) conv kernel for ring r: the learned weights on the
        ring positions, zero everywhere else."""
        K = 2 * r + 1
        w = self.ring_weights[str(r)]
        idx = getattr(self, f"ring_idx_{r}")

        k_flat = w.new_zeros(K * K).scatter(0, idx, w)
        return k_flat.view(1, 1, K, K)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        # s: (B, L, L) raw spins in {-1, +1}
        s_in = s.unsqueeze(1).float()  # (B, 1, L, L)
        channels = []
        for r in self.radii:
            if r == 0:
                channels.append(s_in)  # raw passthrough channel
                continue
            kernel = self._ring_kernel(r)
            padded = F.pad(s_in, (r, r, r, r), mode="circular")
            ring_sum = F.conv2d(padded, kernel)         # (B, 1, L, L)
            channels.append(s_in * ring_sum)             # correlator w/ center spin
        return torch.cat(channels, dim=1)  # (B, n_rings, L, L)


class ResBlock2D(nn.Module):
    """Pre-activation residual block with circular (periodic-BC) convolutions."""

    def __init__(self, channels: int = 8, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.norm  = nn.GroupNorm(1, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size, padding=pad, padding_mode="circular")
        self.conv2 = nn.Conv2d(channels, channels, kernel_size, padding=pad, padding_mode="circular")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm(x))
        h = F.gelu(self.conv1(h))
        h = self.conv2(h)
        return x + h


class NQS_CNN_2D(nn.Module):
    """
    2D ResNet-CNN NQS ansatz (Purely Real).
    Input : s ∈ {±1}^{L×L},  shape (batch, L, L)
    Output: ln Ψ_θ(s),       shape (batch,), float32
    """

    def __init__(self, L: int, channels: int = 8, depth: int = 2, kernel_size: int = 3):
        super().__init__()
        self.ring_embed = RingCorrelatorEmbed(L)
        n_ring_channels = len(self.ring_embed.radii)

        self.proj = nn.Conv2d(n_ring_channels, channels, kernel_size=1)

        self.blocks     = nn.ModuleList([ResBlock2D(channels, kernel_size) for _ in range(depth)])
        self.final_norm = nn.GroupNorm(1, channels)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        x = self.ring_embed(s)          # (B, n_rings, L, L)
        x = F.gelu(x)                    # activation before entering the ResNet
        x = self.proj(x)                 # (B, channels, L, L)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)

        # Flatten all features and pool them into a single real number per sample
        return torch.logsumexp(x.flatten(1), dim=1)     # (B,) real


# ==========================================================================
# 2. Monte Carlo sampler: batched Metropolis with single spin-flip proposals
# ==========================================================================

class MetropolisSampler:
    """
    n_chains independent Metropolis chains.  All chains are updated in one
    batched forward pass per step — the parallelism is across chains, not time.
    """

    def __init__(self, model: NQS_CNN_2D, L: int, n_chains: int = 128, device: str = "cpu"):
        self.model    = torch.compile(model, mode="reduce-overhead")
        self.L        = L
        self.n_chains = n_chains
        self.device   = device
        self._bn      = torch.arange(n_chains, device=device)   # cached batch index
        self.n_accepted_per_chain = torch.zeros(n_chains, dtype=torch.long, device=device)
        self.n_proposed_per_chain = 0

        self.state = torch.where(
            torch.rand(n_chains, L, L, device=device) < 0.5,
            torch.full((), -1.0, device=device),
            torch.full((), +1.0, device=device),
        )

    @torch.no_grad()
    def sweep(self, n_sweeps: int = 1) -> torch.Tensor:
        self.lnpsi = self.model(self.state).clone()
        L, n = self.L, self.n_chains
        total = n_sweeps * L * L
        bn    = self._bn

        ri = torch.randint(0, L, (total, n), device=self.device)
        rj = torch.randint(0, L, (total, n), device=self.device)
        ru = torch.rand(total, n, device=self.device)
        n_acc = torch.zeros(n, dtype=torch.long, device=self.device)   # per-chain accept count, stays on device

        for t in range(total):
          i, j = ri[t], rj[t]

          # flip unconditionally, then undo rejected flips below: every op keeps a
          # fixed shape, which the CUDA graphs behind mode="reduce-overhead" need
          self.state[bn, i, j] *= -1

          lnpsi_new = self.model(self.state).clone()
          accept = ru[t].log() < 2.0 * (lnpsi_new - self.lnpsi)
          n_acc += accept

          current = self.state[bn, i, j]
          sign = torch.where(accept, 1.0, -1.0)
          self.state[bn, i, j] = current * sign

          self.lnpsi = torch.where(accept, lnpsi_new, self.lnpsi)

        self.n_accepted_per_chain = n_acc
        self.n_proposed_per_chain = total
        return self.state

    def acceptance_stats(self) -> dict:
        """MCMC diagnostics for the most recent sweep() call."""
        acc = self.n_accepted_per_chain.double() / max(self.n_proposed_per_chain, 1)
        return {
            "n_accepted"     : int(self.n_accepted_per_chain.sum().item()),
            "n_proposed"     : self.n_proposed_per_chain * self.n_chains,
            "acc_ratio"      : acc.mean().item(),
            "acc_chain_min"  : acc.min().item(),
            "acc_chain_max"  : acc.max().item(),
            "n_frozen_chains": int((self.n_accepted_per_chain == 0).sum().item()),  # chains that never moved
        }


# ==========================================================================
# 3. Hamiltonian: vectorised local energy for 2D TFIM
# ==========================================================================

def local_energy_tfim(
    model      : NQS_CNN_2D,
    s          : torch.Tensor,
    J          ,
    h          ,
    lnpsi_s    : torch.Tensor = None,
    chunk_size : int   = 8192,
) -> torch.Tensor:
    """
    E_loc(s) = -J Σ_{<ij>} s_i s_j  -  h Σ_i [Ψ(s^i)/Ψ(s)]
    """
    B, L, _ = s.shape
    device   = s.device
    N        = L * L

    diag = -J * (
        (s * torch.roll(s, -1, 1)).sum((1, 2)) +
        (s * torch.roll(s, -1, 2)).sum((1, 2))
    )

    if lnpsi_s is None:
        lnpsi_s = model(s)

    flip_i = torch.arange(L, device=device).repeat_interleave(L)
    flip_j = torch.arange(L, device=device).repeat(L)

    s_all  = s.unsqueeze(1).expand(B, N, L, L).clone().reshape(B * N, L, L)
    bn_idx = torch.arange(B * N, device=device)
    s_all[bn_idx, flip_i.repeat(B), flip_j.repeat(B)] *= -1

    lnpsi_flip = torch.cat(
        [model(chunk) for chunk in s_all.split(chunk_size)]
    ).reshape(B, N)

    offdiag = -h * torch.exp(lnpsi_flip - lnpsi_s.unsqueeze(1)).sum(1)
    return diag.to(torch.complex64) + offdiag


# ==========================================================================
# 4. SPRING momentum — dual/kernel formulation
# ==========================================================================

def compute_lnpsi_jacobian(model: NQS_CNN_2D, s: torch.Tensor) -> torch.Tensor:
    params = {k: v.detach() for k, v in model.named_parameters()}
    param_names = list(params.keys())

    def lnpsi_fn(params_dict, s_single):
        return functional_call(model, params_dict, (s_single.unsqueeze(0),))[0]

    jac = vmap(jacrev(lnpsi_fn), in_dims=(None, 0))(params, s)

    flat_chunks = []
    for name in param_names:
        j = jac[name] # (n_chains, *param_shape)
        flat_chunks.append(j.reshape(s.shape[0], -1))

    return torch.cat(flat_chunks, dim=1) # (n_chains, n_params) float32


def sr_spring_update(
    O          : torch.Tensor,
    e_loc      : torch.Tensor,
    p_prev     : torch.Tensor,
    mu         : float = 0.9,
    diag_shift : float = 1e-3,
) -> torch.Tensor:
    n = O.shape[0]
    Obar = O - O.mean(0, keepdim=True)
    ebar = (e_loc - e_loc.mean()).to(O.dtype)

    correction = Obar @ p_prev.to(O.dtype)
    eps_tilde  = ebar - mu * correction

    # Promote Obar and eps_tilde to FP64 BEFORE matrix multiplication to avoid TF32 noise
    dtype_64 = torch.complex128 if O.is_complex() else torch.float64
    Obar_64 = Obar.to(dtype_64)
    eps_64  = eps_tilde.to(dtype_64)

    # Compute T in FP64
    T = Obar_64 @ Obar_64.conj().T

    # Explicitly enforce symmetry/Hermiticity to guarantee real non-negative eigenvalues
    T = 0.5 * (T + T.conj().T)

    # Add diagonal shift
    diag_indices = torch.arange(n, device=T.device)
    T[diag_indices, diag_indices] += diag_shift

    # Solve linear system in double precision
    y_64 = torch.linalg.solve(T, eps_64)
    x_64 = (Obar_64.conj().T @ y_64).real
    x = x_64.to(p_prev.dtype)

    return mu * p_prev + x

def zz_correlation(s):
    """<sz_i sz_{i+r}> for r = 1 .. L/2, averaged over all sites, both lattice directions and all samples."""
    L = s.shape[-1]
    return {
        f"zz_r{r}": 0.5 * ((s * torch.roll(s, -r, 1)).mean() + (s * torch.roll(s, -r, 2)).mean()).item()
        for r in range(1, L // 2 + 1)
    }


# ==========================================================================
# 5. Checkpoint + CSV helpers
# ==========================================================================

def write_csv(log_rows, path):
    """Write the per-iteration training log (all iterations so far, across resumes)."""
    if len(log_rows) == 0:
        return
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)
    os.replace(tmp, path)   # atomic: a kill mid-write never leaves a half-written CSV


def save_checkpoint(path, snapshot, config, log_rows, energy_history, finished):
    """Atomically write everything needed to resume to `path`."""
    ckpt = {
        "format"        : 1,
        "config"        : config,
        "next_iter"     : snapshot["next_iter"],
        "finished"      : finished,
        "model_state"   : {k: v.cpu() for k, v in snapshot["model_state"].items()},
        "p_prev"        : snapshot["p_prev"].cpu(),
        "sampler_state" : snapshot["sampler_state"].cpu(),
        "wall_time"     : snapshot["wall_time"],
        "log_rows"      : list(log_rows),
        "energy_history": list(energy_history),
        "rng_cpu"       : torch.get_rng_state(),
        "rng_cuda"      : torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "saved_at"      : datetime.datetime.now().isoformat(timespec="seconds"),
    }
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


class _SigtermAsInterrupt:
    """Turn SIGTERM (docker stop / vast.ai stop / `kill <pid>`) into KeyboardInterrupt
    so it goes through the same save-on-interrupt path as Ctrl-C."""

    def __enter__(self):
        self._old = None
        if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
            def _handler(signum, frame):
                raise KeyboardInterrupt(f"signal {signum}")
            try:
                self._old = signal.signal(signal.SIGTERM, _handler)
            except (ValueError, OSError):
                self._old = None
        return self

    def __exit__(self, *exc):
        if self._old is not None:
            signal.signal(signal.SIGTERM, self._old)
        return False


# ==========================================================================
# 6. Training loop: VMC with SR+SPRING momentum
# ==========================================================================

def train(
    L               : int   = 10,
    depth           : int   = 4,
    channels        : int   = 8,
    n_chains        : int   = 128,
    n_iters         : int   = 1000,
    burn_in_sweeps  : int   = 5,
    sweeps_per_iter : int   = 2,
    J               : float = 1.0,
    h               : float = 1.0,
    device          : str   = "cpu",
    chunk_size      : int   = 2048,
    max_grad_norm   : float = 1.0,
    sr_lr           : float = 0.02,
    sr_diag_shift_start : float = 1e-2,
    sr_diag_shift_end   : float = 1e-4,
    sr_momentum     : float = 0.9,
    diag_interval   : int   = 0,     # 0 = diagnostics off. N>0 = every N iters.
    time_breakdown  : bool  = True,
    # --- checkpoint / logging ---
    run_dir         : str   = "runs/default",
    ckpt_every      : int   = 25,
    config          : dict  = None,
    resume_ckpt     : dict  = None,
):
    ckpt_path = os.path.join(run_dir, "checkpoint.pt")
    csv_path  = os.path.join(run_dir, "train_log.csv")
    config    = config or {}

    model = NQS_CNN_2D(L=L, channels=channels, depth=depth).to(device)

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state"])
        start_iter     = resume_ckpt["next_iter"]
        log_rows       = list(resume_ckpt["log_rows"])
        energy_history = list(resume_ckpt["energy_history"])
        wall_offset    = resume_ckpt["wall_time"]
        torch.set_rng_state(resume_ckpt["rng_cpu"])
        if resume_ckpt.get("rng_cuda") is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(resume_ckpt["rng_cuda"])
            except Exception as e:   # different number of GPUs etc. — not fatal
                print(f"[resume] could not restore CUDA RNG state ({e}); continuing")
    else:
        start_iter, log_rows, energy_history, wall_offset = 0, [], [], 0.0

    sampler = MetropolisSampler(model, L, n_chains=n_chains, device=device)

    n_params = sum(p.numel() for p in model.parameters())
    if resume_ckpt is not None:
        # restore the Markov chains exactly where they were; no burn-in needed
        # (sweep() recomputes lnpsi from the state itself)
        sampler.state.copy_(resume_ckpt["sampler_state"].to(device))
        p_prev = resume_ckpt["p_prev"].to(device)
        print(f"[resume] restored model, SPRING momentum and {n_chains} chains; "
              f"continuing at iter {start_iter}/{n_iters}")
    else:
        sampler.sweep(burn_in_sweeps)
        p_prev = torch.zeros(n_params, device=device)
        print(f"[info] burn-in: {burn_in_sweeps} sweeps, acceptance = "
              f"{sampler.acceptance_stats()['acc_ratio']:.3f}")

    print(f"[info] optimizer = spring   n_params = {n_params}   n_chains = {n_chains}")
    print(f"[info] ring radii = {model.ring_embed.radii}   n_ring_channels = {len(model.ring_embed.radii)}")
    if diag_interval > 0:
        print(f"[info] full FP64 eigendecomposition diagnostics ON, every {diag_interval} iters")
    else:
        print("[info] full FP64 eigendecomposition diagnostics OFF (diag_interval=0)")
    print(f"[info] checkpoint -> {ckpt_path} (every {ckpt_every} iters and on interrupt)")
    print(f"[info] csv log    -> {csv_path}")

    # "Committed" state = state at the end of the last fully completed iteration.
    # This is what gets saved, so an interrupt in the middle of an iteration
    # never produces a half-updated checkpoint.
    def take_snapshot(next_iter, wall_time):
        return {
            "next_iter"    : next_iter,
            "model_state"  : {k: v.detach().clone() for k, v in model.state_dict().items()},
            "p_prev"       : p_prev.detach().clone(),
            "sampler_state": sampler.state.detach().clone(),
            "wall_time"    : wall_time,
        }

    def persist(finished):
        save_checkpoint(ckpt_path, snapshot, config, log_rows, energy_history, finished)
        write_csv(log_rows, csv_path)

    snapshot = take_snapshot(start_iter, wall_offset)

    timings = {"sweep": 0.0, "jacobian": 0.0, "linalg": 0.0}
    warmup_iters = 5
    is_cuda = torch.device(device).type == "cuda"

    lam_min = lam_max = cond_num = None
    eff_rank = None

    t_start = time.perf_counter() - wall_offset
    interrupted = False
    error = None

    try:
        with _SigtermAsInterrupt():
            for it in range(start_iter, n_iters):

                if time_breakdown and is_cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                sampler.sweep(sweeps_per_iter)

                if time_breakdown and is_cuda:
                    torch.cuda.synchronize()
                t1 = time.perf_counter()

                s = sampler.state.clone()

                with torch.no_grad():
                    e_loc = local_energy_tfim(
                        model, s, J=J, h=h,
                        lnpsi_s=sampler.lnpsi.clone(),
                        chunk_size=chunk_size,
                    )
                    e_mean = e_loc.mean()
                    e_var = e_loc.real.var().item() # Diagnostic: track variance

                frac = it / max(n_iters - 1, 1)
                diag_shift = sr_diag_shift_start + frac * (sr_diag_shift_end - sr_diag_shift_start)

                run_full_diag = diag_interval > 0 and (it % diag_interval == 0)

                with torch.no_grad():
                    O = compute_lnpsi_jacobian(model, s)

                    if time_breakdown and is_cuda:
                        torch.cuda.synchronize()
                    t2 = time.perf_counter()

                    # ------ NUMERICALLY STABLE DIAGNOSTICS (gated) ------
                    if run_full_diag:
                        Obar = O - O.mean(0, keepdim=True)
                        dtype_64 = torch.complex128 if O.is_complex() else torch.float64
                        Obar_64 = Obar.to(dtype_64)

                        T_fp64 = Obar_64 @ Obar_64.conj().T
                        T_fp64 = 0.5 * (T_fp64 + T_fp64.conj().T)  # enforce Hermiticity

                        # full FP64 eigendecomposition — O(n_chains^3), diagnostics only
                        eigvals = torch.linalg.eigvalsh(T_fp64).real
                        lam_min = eigvals.min().item()
                        lam_max = eigvals.max().item()
                        cond_num = lam_max / max(lam_min, 1e-15)
                        eff_rank = (eigvals > 1e-6).sum().item()
                    # ------------------------------------------------------

                    max_param_norm = torch.nn.utils.parameters_to_vector(model.parameters()).norm().item()

                    # observables for the log, measured on this iteration's samples
                    zz = zz_correlation(s)
                    mc = sampler.acceptance_stats()

                    # sr_spring_update's own T + solve is load-bearing and always runs
                    p_new = sr_spring_update(O, e_loc, p_prev, mu=sr_momentum, diag_shift=diag_shift)
                    step = p_new

                    step_norm = step.norm()
                    applied_step = step * (max_grad_norm / step_norm) if step_norm > max_grad_norm else step

                    # Update in place. vector_to_parameters would give every parameter new
                    # storage, moving the addresses the sampler's CUDA graphs were recorded with.
                    offset = 0
                    for prm in model.parameters():
                        numel = prm.numel()
                        prm.sub_(sr_lr * applied_step[offset:offset + numel].view_as(prm))
                        offset += numel
                    p_prev = p_new

                if time_breakdown and is_cuda:
                    torch.cuda.synchronize()
                t3 = time.perf_counter()

                if time_breakdown and it >= start_iter + warmup_iters:
                    timings["sweep"]    += (t1 - t0)
                    timings["jacobian"] += (t2 - t1)
                    timings["linalg"]   += (t3 - t2)

                e_site = e_mean.real.item() / (L * L)
                step_norm_val = step_norm.item()

                # one CSV row per iteration, same columns as original_network.py;
                # eigen-diagnostics are blank on iters where they didn't run
                row = {
                    "iter"        : it,
                    "E_site"      : e_site,
                    "E_var"       : e_var,
                    **zz,
                    "param_norm"  : max_param_norm,
                    "eff_rank"    : eff_rank if run_full_diag else None,
                    "lam_min"     : lam_min  if run_full_diag else None,
                    "lam_max"     : lam_max  if run_full_diag else None,
                    "cond_num"    : cond_num if run_full_diag else None,
                    "diag_shift"  : diag_shift,
                    "step_norm"   : step_norm_val,
                    "step_clipped": step_norm_val > max_grad_norm,
                    **mc,
                    "t_sweep"     : t1 - t0,
                    "t_jacobian"  : t2 - t1,
                    "t_linalg"    : t3 - t2,
                    "wall_time"   : t3 - t_start,
                }

                # ---- commit this iteration ----
                energy_history.append(e_site)
                log_rows.append(row)
                snapshot = take_snapshot(it + 1, t3 - t_start)

                if ckpt_every > 0 and (it + 1) % ckpt_every == 0 and (it + 1) < n_iters:
                    persist(finished=False)

                if it % 10 == 0:
                    if run_full_diag:
                        print(f"iter {it:4d} | E/site = {e_site:.12f} | Var = {e_var:.5f} | "
                              f"Rank = {eff_rank}/{n_chains} | min_eig = {lam_min:.2e} | "
                              f"Cond = {cond_num:.1e} | |w| = {max_param_norm:.2f} | "
                              f"acc = {mc['acc_ratio']:.3f}")
                    else:
                        print(f"iter {it:4d} | E/site = {e_site:.12f} | Var = {e_var:.5f} | "
                              f"|w| = {max_param_norm:.2f} | acc = {mc['acc_ratio']:.3f}  (full-diag off)")

    except KeyboardInterrupt:
        interrupted = True
        print(f"\n[info] Interrupted after {snapshot['next_iter']}/{n_iters} completed iterations.")
    except Exception as e:      # crash (OOM, NaN in solve, ...): still save what we have
        error = e
        print(f"\n[error] {type(e).__name__}: {e}  — saving last completed iteration before re-raising.")

    finished = snapshot["next_iter"] >= n_iters
    # Saving is itself shielded from a second Ctrl-C so the checkpoint is never lost.
    old_int = None
    if threading.current_thread() is threading.main_thread():
        try:
            old_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
        except (ValueError, OSError):
            old_int = None
    try:
        persist(finished=finished)
    finally:
        if old_int is not None:
            signal.signal(signal.SIGINT, old_int)

    if finished:
        print(f"[info] Training complete. Checkpoint: {ckpt_path}")
    else:
        print(f"[info] Checkpoint saved at iter {snapshot['next_iter']}/{n_iters}: {ckpt_path}")
        print(f"[info] Resume with:  python {os.path.basename(__file__)} --resume \"{run_dir}\"")

    if time_breakdown:
        n_timed = max(snapshot["next_iter"] - start_iter - warmup_iters, 1)
        total = sum(timings.values())
        print("\n--- Per-iteration breakdown (this session, excl. warmup, sync'd) ---")
        for k, v in timings.items():
            pct = (v / total * 100) if total > 0 else 0.0
            print(f"{k:>10}: {v/n_timed*1000:.1f} ms/iter  ({pct:.1f}%)")

    if error is not None:
        raise error

    # put the committed parameters back (only differs if interrupted mid-update)
    model.load_state_dict(snapshot["model_state"])
    return model, energy_history, log_rows, finished


# ==========================================================================
# 7. Entry point — CLI (vast.ai / local) or notebook (Colab)
# ==========================================================================

# Config keys that define the run. On --resume these always come from the checkpoint.
RUN_KEYS = ["L", "depth", "channels", "n_iters", "J", "h", "sr_lr",
            "sr_diag_shift_start", "sr_diag_shift_end", "sr_momentum",
            "diag_interval", "max_grad_norm", "n_chains", "sweeps_per_iter", "burn_in_sweeps"]


def build_parser():
    p = argparse.ArgumentParser(description="Train the ring-correlator 2D CNN NQS on the TFIM.")
    p.add_argument("--L",               type=int,   default=16,  help="lattice side length")
    p.add_argument("--depth",           type=int,   default=2,   help="number of residual blocks")
    p.add_argument("--channels",        type=int,   default=8,   help="conv channels")
    p.add_argument("--n_iters",         type=int,   default=1500, help="optimizer steps")
    p.add_argument("--J",               type=float, default=1.0,  help="Ising coupling")
    p.add_argument("--h",               type=float, default=3.05,  help="transverse field")
    p.add_argument("--chunk_size",      type=int,   default=650 * 16*16, help="flip-batch chunk size (tune for VRAM)")
    p.add_argument("--device",          type=str,   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--sr_lr",           type=float, default=0.02, help="SPRING step size")
    p.add_argument("--sr_diag_shift_start", type=float, default=1e-2)
    p.add_argument("--sr_diag_shift_end",   type=float, default=1e-4)
    p.add_argument("--sr_momentum",     type=float, default=0.9, help="SPRING momentum factor mu")
    p.add_argument("--max_grad_norm",   type=float, default=1.0, help="clipping SR step")
    p.add_argument("--diag_interval",   type=int,   default=100,
                   help="run full FP64 eigendecomposition diagnostics every N iters (0 = never)")
    p.add_argument("--time_breakdown",  action=argparse.BooleanOptionalAction, default=True,
                   help="print per-iteration timing breakdown (sweep/jacobian/linalg)")
    # checkpoint / output
    p.add_argument("--out_dir",    type=str, default="runs", help="parent folder for run directories")
    p.add_argument("--run_name",   type=str, default=None,
                   help="run directory name (default: v3_L{L}_h{h}_{timestamp})")
    p.add_argument("--ckpt_every", type=int, default=25,
                   help="also write checkpoint + CSV every N iters (0 = only on interrupt/finish)")
    p.add_argument("--resume",     type=str, default=None,
                   help="run directory (or checkpoint.pt path) to continue from")
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)

    resume_ckpt = None
    if args.resume:
        ckpt_file = args.resume
        if os.path.isdir(ckpt_file):
            ckpt_file = os.path.join(ckpt_file, "checkpoint.pt")
        if not os.path.isfile(ckpt_file):
            sys.exit(f"[resume] no checkpoint found at '{ckpt_file}'")
        resume_ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        run_dir = os.path.dirname(os.path.abspath(ckpt_file))
        cfg = resume_ckpt["config"]
        if resume_ckpt.get("finished"):
            print(f"[resume] '{ckpt_file}' is already finished "
                  f"({resume_ckpt['next_iter']}/{cfg['n_iters']} iters). Nothing to do.")
            return
        # the run's physics/optimizer settings come from the checkpoint, not the CLI
        defaults = vars(p.parse_args([]))
        for k in RUN_KEYS:
            if k in vars(args) and vars(args)[k] != defaults[k] and vars(args)[k] != cfg[k]:
                print(f"[resume] ignoring --{k}={vars(args)[k]}; using checkpoint value {cfg[k]}")
        print(f"[resume] {ckpt_file} (saved {resume_ckpt.get('saved_at')}), "
              f"iter {resume_ckpt['next_iter']}/{cfg['n_iters']}")
    else:
        n_chains, sweeps_per_iter, burn_in_sweeps = 650, 8, 10
        cfg = {k: getattr(args, k) for k in RUN_KEYS if hasattr(args, k)}
        cfg.update(n_chains=n_chains, sweeps_per_iter=sweeps_per_iter, burn_in_sweeps=burn_in_sweeps)
        name = args.run_name or f"v3_L{args.L}_h{args.h}_{datetime.datetime.now():%Y%m%d-%H%M%S}"
        run_dir = os.path.join(args.out_dir, name)
        if os.path.exists(os.path.join(run_dir, "checkpoint.pt")):
            sys.exit(f"[info] '{run_dir}' already has a checkpoint. Use --resume \"{run_dir}\" "
                     f"or pick another --run_name.")

    os.makedirs(run_dir, exist_ok=True)
    print(f"[info] run dir: {run_dir}")
    print(f"[info] L={cfg['L']}: n_chains={cfg['n_chains']}, "
          f"sweeps_per_iter={cfg['sweeps_per_iter']}, burn_in_sweeps={cfg['burn_in_sweeps']}")

    model, energy_history, log_rows, finished = train(
        L=cfg["L"], depth=cfg["depth"], channels=cfg["channels"],
        n_chains=cfg["n_chains"], n_iters=cfg["n_iters"],
        sweeps_per_iter=cfg["sweeps_per_iter"], burn_in_sweeps=cfg["burn_in_sweeps"],
        J=cfg["J"], h=cfg["h"],
        device=args.device, chunk_size=args.chunk_size,
        max_grad_norm=cfg["max_grad_norm"],
        sr_lr=cfg["sr_lr"],
        sr_diag_shift_start=cfg["sr_diag_shift_start"],
        sr_diag_shift_end=cfg["sr_diag_shift_end"],
        sr_momentum=cfg["sr_momentum"],
        diag_interval=cfg["diag_interval"],
        time_breakdown=args.time_breakdown,
        run_dir=run_dir,
        ckpt_every=args.ckpt_every,
        config=cfg,
        resume_ckpt=resume_ckpt,
    )

    # plain state_dict of the (uncompiled) model
    torch.save(model.state_dict(), os.path.join(run_dir, "model_params.pt"))
    print(f"[info] Model parameters saved to '{os.path.join(run_dir, 'model_params.pt')}'")
    print(f"[info] Training log ({len(log_rows)} iterations) in "
          f"'{os.path.join(run_dir, 'train_log.csv')}'")

    if len(energy_history) > 0:
        print(f"\n[info] Final E/site = {energy_history[-1]:.6f}   "
              f"(over {len(energy_history)} recorded iterations)")
        plt.figure(figsize=(6, 4))
        plt.plot(energy_history)
        plt.xlabel("iteration")
        plt.ylabel("E / site")
        title_suffix = "" if finished else "  [partial / interrupted run]"
        plt.title(f"2D CNN NQS (SPRING) — {cfg['L']}×{cfg['L']} TFIM  "
                  f"(J={cfg['J']}, h={cfg['h']}){title_suffix}")
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, "energy.png"), dpi=150)
        if IN_NOTEBOOK:
            plt.show()
    else:
        print("\n[info] No iterations completed — nothing to plot.")

    return model, energy_history, log_rows


if __name__ == "__main__":
    main()
