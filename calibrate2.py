"""
Quick calibration: find r values that produce well-ordered SH morphologies.
The SH model needs r > r_c (critical value) to order.
For the conserved SH model: r_c ~ 0 (any r > 0 orders eventually).
Key: need enough steps for the amplitude to grow from noise level.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
from numpy.fft import fftn, ifftn
from dynamics.phase_field import (
    make_k_grid, step_sh, gyroid_level_set,
    gyroid_similarity, euler_proxy, structure_factor_1d
)

def test_params(nx=32, nsteps=2000, dt=0.5, r_explore=0.02, r_bias=0.08,
                q0=None, seed=42):
    if q0 is None:
        q0 = 2 * np.pi / 16.0

    K2, _, _, _ = make_k_grid(nx, nx, nx, dx=1.0)
    g = gyroid_level_set(nx, nx, nx, a=16.0)
    phi_gyroid = np.tanh(g / 0.3)
    gyroid_mask = np.exp(-g**2 / (2 * 0.25**2))

    schedule = [
        dict(name='exploration', start=0.00, end=0.35,
             r=r_explore, eta=0.0, zeta=0.0, L=0.0),
        dict(name='bias',        start=0.35, end=0.70,
             r=r_bias,   eta=0.0, zeta=0.0, L=0.0),
        dict(name='lock',        start=0.70, end=1.00,
             r=r_bias,   eta=0.0, zeta=0.05, L=1.0),
    ]

    base_params = dict(r=r_explore, u=1.0, q0=q0,
                       phi_gyroid=phi_gyroid, gyroid_mask=gyroid_mask)

    rng = np.random.default_rng(seed)
    psi = rng.normal(0.0, 0.01, (nx, nx, nx))
    psi_hat = fftn(psi)
    last_good = psi_hat.copy()

    for step in range(1, nsteps + 1):
        frac = step / nsteps
        params = dict(base_params)
        for stage in schedule:
            if stage['start'] <= frac < stage['end']:
                params.update({k: stage.get(k, 0.0)
                                for k in ('r', 'eta', 'zeta', 'L')})
                break
        else:
            params.update({k: schedule[-1].get(k, 0.0)
                           for k in ('r', 'eta', 'zeta', 'L')})

        psi_hat_new = step_sh(psi_hat, K2, params, dt)
        if not np.all(np.isfinite(psi_hat_new)):
            psi_hat = last_good.copy()
            continue
        last_good = psi_hat_new.copy()
        psi_hat = psi_hat_new

    psi_final = np.real(ifftn(psi_hat))
    psi_final = np.clip(psi_final, -3.0, 3.0)
    phi_std = np.std(psi_final)
    phi_max = np.max(np.abs(psi_final))
    gs = gyroid_similarity(psi_final, phi_gyroid)
    ep = euler_proxy(psi_final)
    q, S = structure_factor_1d(psi_final)
    q_peak = q[np.argmax(S)] if np.any(S > 0) else 0.0
    return phi_std, phi_max, gs, ep, q_peak

print("SH Calibration: r_explore / r_bias scan")
print(f"{'r_exp':>6} {'r_bias':>7} {'phi_std':>9} {'phi_max':>9} "
      f"{'gs':>8} {'euler':>9} {'q_peak':>8}")
print("-" * 65)

for r_exp in [0.02, 0.05, 0.10]:
    for r_bias in [0.05, 0.10, 0.20, 0.40]:
        try:
            phi_std, phi_max, gs, ep, q_peak = test_params(
                nx=32, nsteps=2000, dt=0.5,
                r_explore=r_exp, r_bias=r_bias, seed=42
            )
            flag = " *** GOOD ***" if 0.1 < phi_std < 1.5 else ""
            print(f"{r_exp:6.3f} {r_bias:7.3f} {phi_std:9.4f} {phi_max:9.4f} "
                  f"{gs:8.4f} {ep:9.5f} {q_peak:8.4f}{flag}")
        except Exception as e:
            print(f"{r_exp:6.3f} {r_bias:7.3f}  ERROR: {e}")
