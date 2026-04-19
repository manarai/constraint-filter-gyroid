"""
sweep.py — Schedule comparison and curvature-loading sweep.

Four schedules, identical initial conditions and final parameters:
  A_staged       : Explore → Bias → Lock  (correct developmental order)
  A_staged+topo  : Explore → Bias+Topo → Lock  (with topology bias)
  B_wrong_order  : Bias → Explore → Lock  (wrong order)
  C_static       : Static (no staging, constant r=r_bias throughout)

Curvature-loading sweep:
  Vary r_bias from r_explore to r_max with the correct (A) schedule.
  This models protein-loading P ∈ [0, 1] tuning the ordering strength.
"""

import numpy as np
from dynamics.phase_field import (
    PhaseFieldSolver, gyroid_similarity, euler_proxy,
    structure_factor_1d
)
from optics.optical_filter import bandgap_proxy, angular_robustness


# ── Schedule definitions ──────────────────────────────────────────────────────

def make_schedule_A(r_explore=0.05, r_bias=0.15):
    """Correct staged schedule: Explore → Bias → Lock."""
    return [
        dict(name='exploration', start=0.00, end=0.35,
             r=r_explore, eta=0.0, zeta_lock=0.0),
        dict(name='bias',        start=0.35, end=0.70,
             r=r_bias,   eta=0.0, zeta_lock=0.0),
        dict(name='lock',        start=0.70, end=1.00,
             r=r_bias,   eta=0.0, zeta_lock=0.05),
    ]


def make_schedule_A_topo(r_explore=0.05, r_bias=0.15, eta=0.02):
    """Staged + topology bias: Explore → Bias+Topo → Lock."""
    return [
        dict(name='exploration', start=0.00, end=0.35,
             r=r_explore, eta=0.0,  zeta_lock=0.0),
        dict(name='bias+topo',   start=0.35, end=0.70,
             r=r_bias,    eta=eta,  zeta_lock=0.0),
        dict(name='lock',        start=0.70, end=1.00,
             r=r_bias,    eta=eta,  zeta_lock=0.05),
    ]


def make_schedule_B(r_explore=0.05, r_bias=0.15):
    """Wrong order: Bias → Explore → Lock."""
    return [
        dict(name='bias',        start=0.00, end=0.35,
             r=r_bias,    eta=0.0, zeta_lock=0.0),
        dict(name='exploration', start=0.35, end=0.70,
             r=r_explore, eta=0.0, zeta_lock=0.0),
        dict(name='lock',        start=0.70, end=1.00,
             r=r_bias,    eta=0.0, zeta_lock=0.05),
    ]


def make_schedule_C(r_bias=0.15):
    """Static: constant r=r_bias throughout (no staging, but with lock)."""
    return [
        dict(name='static', start=0.00, end=1.00,
             r=r_bias, eta=0.0, zeta_lock=0.03),
    ]


# ── Schedule comparison ───────────────────────────────────────────────────────

def run_schedule_comparison(nx=48, nsteps=3000, dt=1.0, seed=42,
                             r_explore=0.05, r_bias=0.15,
                             verbose=True):
    """
    Run all four schedules on identical initial conditions.
    Returns dict of results keyed by schedule name.
    """
    schedules = {
        'A_staged':       make_schedule_A(r_explore, r_bias),
        'A_staged+topo':  make_schedule_A_topo(r_explore, r_bias),
        'B_wrong_order':  make_schedule_B(r_explore, r_bias),
        'C_static':       make_schedule_C(r_bias),
    }

    results = {}
    for name, sched in schedules.items():
        if verbose:
            print(f"\n{'='*60}")
            print(f"  Running schedule: {name}")
            print(f"{'='*60}")

        solver = PhaseFieldSolver(
            nx=nx, ny=nx, nz=nx,
            dt=dt, nsteps=nsteps, seed=seed,
            schedule=sched
        )
        snaps, hist = solver.run(save_every=300, verbose=verbose)

        phi = solver.phi_final
        gap = bandgap_proxy(phi)
        ang = angular_robustness(phi, n_directions=12)

        results[name] = {
            'phi_final':  phi,
            'history':    hist,
            'snapshots':  snaps,
            'gap_proxy':  gap,
            'robustness': ang['mean_robustness'],
            'ang_result': ang,
        }
        if verbose:
            gs_f = hist[-1][3] if hist else 0.0
            print(f"  → gap_proxy={gap:.4f}, "
                  f"robustness={ang['mean_robustness']:.4f}, "
                  f"gs_final={gs_f:.4f}")

    return results


# ── Curvature-loading sweep ───────────────────────────────────────────────────

def curvature_loading_sweep(P_values=None, nx=48, nsteps=2500, dt=1.0,
                             seed=42, r_explore=0.05, r_bias_max=0.20,
                             verbose=True):
    """
    Sweep protein-loading P ∈ [0, 1] using the staged schedule.
    P linearly interpolates r_bias from r_explore to r_bias_max.
    """
    if P_values is None:
        P_values = [0.0, 0.25, 0.5, 0.75, 1.0]

    results = []
    for P in P_values:
        r_bias = r_explore + P * (r_bias_max - r_explore)
        if verbose:
            print(f"\n  P={P:.2f}  r_bias={r_bias:.4f}")

        sched = make_schedule_A(r_explore=r_explore, r_bias=r_bias)
        solver = PhaseFieldSolver(
            nx=nx, ny=nx, nz=nx,
            dt=dt, nsteps=nsteps, seed=seed,
            schedule=sched
        )
        _, hist = solver.run(save_every=500, verbose=verbose)

        phi = solver.phi_final
        gap = bandgap_proxy(phi)
        ang = angular_robustness(phi, n_directions=12)
        ff  = float(np.mean(phi > 0.0))

        q, S = structure_factor_1d(phi)
        q_peak = q[np.argmax(S)] if np.any(S > 0) else 1e-4
        lam = 2 * np.pi / q_peak if q_peak > 1e-4 else np.nan

        gs_f = hist[-1][3] if hist else 0.0

        results.append({
            'P':            P,
            'r_bias':       r_bias,
            'phi_final':    phi,
            'history':      hist,
            'gap_proxy':    gap,
            'robustness':   ang['mean_robustness'],
            'filling_frac': ff,
            'lambda_peak':  lam,
            'gs_final':     gs_f,
        })
        if verbose:
            print(f"  → gap={gap:.4f}, rob={ang['mean_robustness']:.4f}, "
                  f"lambda={lam:.1f}, gs={gs_f:.4f}")

    return results
