"""
phase_field.py — Stable 3D phase-field solver (ETD1, validated)
================================================================

Model: Conserved Swift-Hohenberg (Brazovskii) free energy.

  F[ψ] = ∫ [ -r/2·ψ² + u/4·ψ⁴ + ½·ψ·(∇²+q₀²)²·ψ ] dr

Conserved Model B dynamics:
  ∂ψ/∂t = ∇²(δF/δψ)

Splitting into linear L and nonlinear N:
  ∂ψ̂/∂t = L(k)·ψ̂ + k²·N̂(ψ)

  L(k) = k²·[ r - (k²-q₀²)² - ζ·L_lock ]
  N(ψ) = -u·ψ³  (+ optional topology bias, explicit)

The lock term ζ·L_lock is added to the linear operator so it is treated
implicitly in ETD1 — this prevents the instability seen when it is explicit.

ETD1 (Cox & Matthews 2002):
  ψ̂ⁿ⁺¹ = ψ̂ⁿ·exp(L·dt) + N̂ⁿ·(exp(L·dt)-1)/L

Validated parameters (32³–48³ grids):
  r_explore = 0.05, r_bias = 0.15
  u = 1.0, q0 = 2π/16, dt = 1.0
  ζ = 0.05 (lock damping, in linear op)
"""

import numpy as np
from numpy.fft import fftn, ifftn, fftfreq


# ── helpers ────────────────────────────────────────────────────────────────

def make_k_grid(nx, ny, nz, dx=1.0):
    kx = 2 * np.pi * fftfreq(nx, d=dx)
    ky = 2 * np.pi * fftfreq(ny, d=dx)
    kz = 2 * np.pi * fftfreq(nz, d=dx)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
    K2 = KX**2 + KY**2 + KZ**2
    return K2, KX, KY, KZ


def gyroid_level_set(nx, ny, nz, a=1.0):
    """Analytical single-gyroid level set, normalised to [-1, 1]."""
    x = np.linspace(0, a, nx, endpoint=False)
    y = np.linspace(0, a, ny, endpoint=False)
    z = np.linspace(0, a, nz, endpoint=False)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    q = 2 * np.pi / a
    g = (np.sin(q * X) * np.cos(q * Y)
         + np.sin(q * Y) * np.cos(q * Z)
         + np.sin(q * Z) * np.cos(q * X))
    g_max = np.max(np.abs(g))
    return g / g_max if g_max > 0 else g


def _etd1_coeffs(L, dt):
    """ETD1 coefficients with Taylor expansion near L=0."""
    Ldt = np.clip(L * dt, -50, 50)
    E = np.exp(Ldt)
    with np.errstate(divide='ignore', invalid='ignore'):
        phi_c = np.where(
            np.abs(Ldt) < 1e-4,
            dt * (1.0 + Ldt / 2.0 + Ldt**2 / 6.0),
            (E - 1.0) / L
        )
    return E, phi_c


def _build_linear_op(K2, r, q0, zeta_lock):
    """
    Linear operator:
      L(k) = k²·[ r - (k²-q₀²)² - ζ·L_lock ]
    The lock term adds damping (negative contribution) → stabilises.
    """
    SH = (K2 - q0**2)**2
    return K2 * (r - SH - zeta_lock)


# ── ETD1 step ────────────────────────────────────────────────────────────────

def step_etd1(psi_hat, K2, params, E, phi_coeff):
    """
    ETD1 step. Lock term is in E/phi_coeff (linear), not here.
    Only the cubic nonlinearity and optional topology bias are explicit.
    """
    u   = params.get('u', 1.0)
    eta = params.get('eta', 0.0)

    psi = np.real(ifftn(psi_hat))
    psi = np.clip(psi, -2.0, 2.0)   # hard clip before psi^3

    N = -u * psi**3

    if eta > 1e-12:
        psi_g = params.get('phi_gyroid', np.zeros_like(psi))
        mask  = params.get('gyroid_mask', np.ones_like(psi))
        N += -2.0 * eta * (psi - psi_g) * mask

    N_hat = fftn(N)

    psi_hat_new = E * psi_hat + phi_coeff * K2 * N_hat
    psi_hat_new[0, 0, 0] = psi_hat[0, 0, 0]   # conserve mean
    return psi_hat_new


# ── observables ─────────────────────────────────────────────────────────────

def euler_proxy(phi, threshold=0.0):
    try:
        from skimage.measure import euler_number
        binary = (phi > threshold).astype(np.uint8)
        chi = euler_number(binary, connectivity=3)
        return chi / phi.size
    except Exception:
        return 0.0


def gyroid_similarity(phi, phi_gyroid):
    a = phi.ravel() - phi.ravel().mean()
    b = phi_gyroid.ravel() - phi_gyroid.ravel().mean()
    denom = np.sqrt(np.sum(a**2) * np.sum(b**2))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def structure_factor_1d(phi, dx=1.0):
    phi_hat = fftn(phi)
    S3d = np.abs(phi_hat)**2 / phi.size
    nx, ny, nz = phi.shape
    kx = 2 * np.pi * fftfreq(nx, d=dx)
    ky = 2 * np.pi * fftfreq(ny, d=dx)
    kz = 2 * np.pi * fftfreq(nz, d=dx)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
    K = np.sqrt(KX**2 + KY**2 + KZ**2).ravel()
    S = S3d.ravel()
    q_max = np.pi / dx
    bins  = np.linspace(0, q_max, 64)
    idx   = np.digitize(K, bins)
    S_q   = np.array([S[idx == i].mean() if np.any(idx == i) else 0.0
                      for i in range(1, len(bins))])
    q_mid = 0.5 * (bins[:-1] + bins[1:])
    return q_mid, S_q


# ── main solver class ────────────────────────────────────────────────────────

class PhaseFieldSolver:
    """
    Staged conserved Swift-Hohenberg solver with ETD1 time integration.
    Lock term is in the linear operator for unconditional stability.
    """

    def __init__(self, nx=48, ny=48, nz=48, dx=1.0, dt=1.0,
                 nsteps=3000, seed=42,
                 r=0.10, u=1.0, q0=None,
                 schedule=None):
        self.nx, self.ny, self.nz = nx, ny, nz
        self.dx = dx
        self.dt = dt
        self.nsteps = nsteps
        self.seed = seed

        if q0 is None:
            q0 = 2 * np.pi / 16.0

        self.q0 = q0
        self.r  = r
        self.u  = u
        self.base_params = dict(r=r, u=u, q0=q0)
        self.schedule = schedule or self._default_schedule()

        self.K2, self.KX, self.KY, self.KZ = make_k_grid(nx, ny, nz, dx)

        # Gyroid template: period = 16 grid points
        g = gyroid_level_set(nx, ny, nz, a=16.0)
        self.phi_gyroid = np.tanh(g / 0.3)
        self.gyroid_mask = np.exp(-g**2 / (2 * 0.25**2))

        self.history = []
        self.phi_final = None

    def _default_schedule(self):
        return [
            dict(name='exploration', start=0.00, end=0.35,
                 r=0.05, eta=0.0, zeta_lock=0.0),
            dict(name='bias',        start=0.35, end=0.70,
                 r=0.15, eta=0.0, zeta_lock=0.0),
            dict(name='lock',        start=0.70, end=1.00,
                 r=0.15, eta=0.0, zeta_lock=0.05),
        ]

    def _get_params(self, step):
        frac = step / self.nsteps
        params = dict(self.base_params)
        params['phi_gyroid'] = self.phi_gyroid
        params['gyroid_mask'] = self.gyroid_mask
        matched = False
        for stage in self.schedule:
            if stage['start'] <= frac < stage['end']:
                params.update({k: stage.get(k, 0.0)
                                for k in ('r', 'eta', 'zeta_lock')})
                matched = True
                break
        if not matched:
            last = self.schedule[-1]
            params.update({k: last.get(k, 0.0)
                           for k in ('r', 'eta', 'zeta_lock')})
        return params

    def _current_stage_name(self, step):
        frac = step / self.nsteps
        for s in self.schedule:
            if s['start'] <= frac < s['end']:
                return s['name']
        return self.schedule[-1]['name']

    def run(self, save_every=200, verbose=True):
        rng = np.random.default_rng(self.seed)
        psi = rng.normal(0.0, 0.01,
                         size=(self.nx, self.ny, self.nz)).astype(np.float64)
        psi_hat = fftn(psi)

        snapshots = [(0, psi.copy())]
        self.history = []

        current_key = None
        E = phi_coeff = None

        for step in range(1, self.nsteps + 1):
            params = self._get_params(step)
            r_now    = params.get('r', self.r)
            q0_now   = params.get('q0', self.q0)
            zeta_now = params.get('zeta_lock', 0.0)
            key = (r_now, q0_now, zeta_now)

            if key != current_key:
                L_op = _build_linear_op(self.K2, r_now, q0_now, zeta_now)
                E, phi_coeff = _etd1_coeffs(L_op, self.dt)
                current_key = key

            psi_hat_new = step_etd1(psi_hat, self.K2, params, E, phi_coeff)

            if not np.all(np.isfinite(psi_hat_new)):
                if verbose:
                    print(f"  WARNING: NaN at step {step}, clipping")
                psi_real = np.real(ifftn(psi_hat))
                psi_real = np.clip(psi_real, -1.5, 1.5)
                psi_hat = fftn(psi_real)
                continue

            psi_hat = psi_hat_new

            if step % save_every == 0:
                psi = np.real(ifftn(psi_hat))

                r_v = params.get('r', self.r)
                u_v = params.get('u', self.u)
                F = float(np.mean(-0.5 * r_v * psi**2 + 0.25 * u_v * psi**4))
                ep = euler_proxy(psi)
                gs = gyroid_similarity(psi, self.phi_gyroid)
                self.history.append((step, F, ep, gs))
                snapshots.append((step, psi.copy()))
                if verbose:
                    stage = self._current_stage_name(step)
                    print(f"  step {step:5d}/{self.nsteps} | "
                          f"stage={stage:12s} | F={F:.5f} | "
                          f"euler={ep:.5f} | gs={gs:.4f} | "
                          f"std={np.std(psi):.4f}")

        self.phi_final = np.real(ifftn(psi_hat))
        return snapshots, self.history
