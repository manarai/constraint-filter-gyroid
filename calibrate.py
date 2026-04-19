"""
Calibrate Ohta-Kawasaki parameters for stable bicontinuous morphologies.

The OK model in 3D with conserved dynamics produces:
  - alpha << kappa*q0^2: lamellar (sheets)
  - alpha ~ kappa*q0^2 / 4: bicontinuous (gyroid/diamond)
  - alpha >> kappa*q0^2: disordered / microphase

The characteristic wavenumber is:
  q* = (alpha / (2*kappa))^(1/4)

For q0 = pi/8 (one period per 16 grid points on a 48-grid):
  kappa = 0.01, alpha = 0.001 → q* ~ 0.4

Key: epsilon must be small enough that phi stays in [-1, 1] range.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
from numpy.fft import fftn, ifftn, fftfreq
from dynamics.phase_field import (
    make_k_grid, _inv_laplacian_hat, step_ok, gyroid_level_set,
    gyroid_similarity, euler_proxy, structure_factor_1d
)

def quick_run(nx=32, nsteps=1000, dt=0.05, epsilon=0.05, kappa=0.01,
              alpha_explore=0.0005, alpha_bias=0.003, seed=42):
    """Quick test run with given parameters."""
    K2, KX, KY, KZ = make_k_grid(nx, nx, nx, dx=1.0)
    inv_K2 = _inv_laplacian_hat(K2)

    rng = np.random.default_rng(seed)
    phi = rng.normal(0.0, 0.01, (nx, nx, nx))
    phi_hat = fftn(phi)

    g = gyroid_level_set(nx, nx, nx, a=nx)
    phi_gyroid = np.tanh(g / 0.3)
    gyroid_mask = np.exp(-g**2 / (2 * 0.25**2))

    schedule = [
        dict(name='exploration', start=0.00, end=0.35,
             alpha=alpha_explore, eta=0.0, zeta=0.0, L=0.0),
        dict(name='bias',        start=0.35, end=0.70,
             alpha=alpha_bias,   eta=0.0, zeta=0.0, L=0.0),
        dict(name='lock',        start=0.70, end=1.00,
             alpha=alpha_bias,   eta=0.0, zeta=0.1, L=1.0),
    ]

    base_params = dict(epsilon=epsilon, kappa=kappa, q0=1.0,
                       phi_gyroid=phi_gyroid, gyroid_mask=gyroid_mask)

    last_good = phi_hat.copy()
    for step in range(1, nsteps + 1):
        frac = step / nsteps
        params = dict(base_params)
        for stage in schedule:
            if stage['start'] <= frac < stage['end']:
                params.update({k: stage.get(k, 0.0)
                                for k in ('alpha', 'eta', 'zeta', 'L')})
                break
        else:
            params.update({k: schedule[-1].get(k, 0.0)
                           for k in ('alpha', 'eta', 'zeta', 'L')})

        phi_hat_new = step_ok(phi_hat, K2, inv_K2, params, dt)
        if not np.all(np.isfinite(phi_hat_new)):
            phi_hat = last_good.copy()
            continue
        last_good = phi_hat_new.copy()
        phi_hat = phi_hat_new

    phi_final = np.real(ifftn(phi_hat))
    phi_max = np.max(np.abs(phi_final))
    phi_std = np.std(phi_final)
    gs = gyroid_similarity(phi_final, phi_gyroid)
    ep = euler_proxy(phi_final)
    q, S = structure_factor_1d(phi_final)
    q_peak = q[np.argmax(S)] if np.any(S > 0) else 0.0
    return phi_max, phi_std, gs, ep, q_peak, phi_final


print("Parameter calibration scan")
print(f"{'eps':>6} {'kappa':>7} {'alpha_b':>8} {'phi_max':>8} "
      f"{'phi_std':>8} {'gs':>7} {'euler':>8} {'q_peak':>8}")
print("-" * 70)

# Scan over epsilon and alpha_bias
for eps in [0.02, 0.05, 0.08]:
    for kappa in [0.005, 0.01, 0.02]:
        for alpha_b in [0.001, 0.003, 0.005]:
            try:
                phi_max, phi_std, gs, ep, q_peak, phi = quick_run(
                    nx=32, nsteps=800, dt=0.05,
                    epsilon=eps, kappa=kappa,
                    alpha_explore=alpha_b * 0.2,
                    alpha_bias=alpha_b,
                    seed=42
                )
                print(f"{eps:6.3f} {kappa:7.4f} {alpha_b:8.4f} "
                      f"{phi_max:8.3f} {phi_std:8.4f} "
                      f"{gs:7.4f} {ep:8.5f} {q_peak:8.4f}")
            except Exception as e:
                print(f"{eps:6.3f} {kappa:7.4f} {alpha_b:8.4f} ERROR: {e}")
