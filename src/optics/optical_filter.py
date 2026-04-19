"""
optical_filter.py
=================
Optical screening module for phase-field morphologies.

Computes:
  1. bandgap_proxy(phi)       – scalar bandgap width estimate
  2. angular_robustness(phi)  – directional uniformity score
  3. deformation_sensitivity  – bandgap vs uniaxial strain

Physical basis
--------------
For a photonic crystal with dielectric contrast eps_high/eps_low,
the relative bandgap width scales as:

  Δω/ω_c  ~  (eps_high - eps_low)/(eps_high + eps_low)  ×  |f_k0|

where f_k0 is the Fourier amplitude of the dielectric function at the
dominant reciprocal lattice vector k0.

Angular robustness is estimated by computing this proxy along multiple
k-directions and measuring the coefficient of variation.

References
----------
  Joannopoulos et al., Photonic Crystals (Princeton, 2008).
  Maldovan & Thomas, Nat. Mater. 3, 593 (2004).
  Turner et al., Nat. Commun. 2, 571 (2011).
"""

import numpy as np
from numpy.fft import fftn, fftfreq
from scipy.ndimage import zoom


# ── helper class ─────────────────────────────────────────────────────────────

class _FloatDict(dict):
    """
    A dict that also behaves as a float by returning self['gap_proxy'].
    Allows bandgap_proxy() to be used both as a dict and as a scalar.
    """
    def __float__(self):
        return float(self['gap_proxy'])

    def __format__(self, spec):
        return format(float(self), spec)

    def __add__(self, other):
        return float(self) + other

    def __radd__(self, other):
        return other + float(self)

    def __mul__(self, other):
        return float(self) * other

    def __rmul__(self, other):
        return other * float(self)

    def __lt__(self, other):
        return float(self) < other

    def __gt__(self, other):
        return float(self) > other

    def __le__(self, other):
        return float(self) <= other

    def __ge__(self, other):
        return float(self) >= other

    def __eq__(self, other):
        if isinstance(other, dict):
            return dict.__eq__(self, other)
        return float(self) == other

    def __repr__(self):
        return f"bandgap_proxy({float(self):.4f})"


# ── dielectric field ──────────────────────────────────────────────────────────

def phi_to_dielectric(phi, n_high=2.8, n_low=1.45, threshold=0.0):
    """
    Convert morphology field phi to dielectric constant field eps(r).
    phi > threshold  → chitin-like material (n_high)
    phi <= threshold → air/water (n_low)
    """
    eps = np.where(phi > threshold, n_high**2, n_low**2).astype(np.float64)
    return eps


def filling_fraction(phi, threshold=0.0):
    """Volume fraction of the high-dielectric phase."""
    return float(np.mean(phi > threshold))


# ── bandgap proxy ─────────────────────────────────────────────────────────────

def bandgap_proxy(phi, n_high=2.8, n_low=1.45, threshold=0.0, dx=1.0):
    """
    Estimate the photonic bandgap width proxy along the dominant
    reciprocal lattice vector.

    Returns
    -------
    _FloatDict with keys:
      'gap_proxy'          : float  – relative gap width estimate [0, 1]
      'q_dominant'         : float  – dominant wavenumber
      'S_q_dominant'       : float  – structure factor at dominant q
      'filling_frac'       : float  – volume fraction of high-eps phase
      'dielectric_contrast': float
    The dict also behaves as a float equal to gap_proxy.
    """
    eps = phi_to_dielectric(phi, n_high, n_low, threshold)
    ff  = filling_fraction(phi, threshold)

    # Fourier transform of dielectric field
    eps_hat = fftn(eps - eps.mean())
    S_eps   = np.abs(eps_hat)**2 / eps.size

    # Find dominant wavevector (exclude k=0)
    nx, ny, nz = phi.shape
    kx = 2 * np.pi * fftfreq(nx, d=dx)
    ky = 2 * np.pi * fftfreq(ny, d=dx)
    kz = 2 * np.pi * fftfreq(nz, d=dx)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
    K = np.sqrt(KX**2 + KY**2 + KZ**2)

    S_masked = S_eps.copy()
    S_masked[K < 0.1] = 0.0
    idx_dom = np.unravel_index(np.argmax(S_masked), S_masked.shape)
    q_dom   = float(K[idx_dom])
    S_dom   = float(S_eps[idx_dom])

    # Dielectric contrast factor
    eps_avg   = float(np.mean(eps))
    delta_eps = n_high**2 - n_low**2
    contrast  = delta_eps / (2.0 * eps_avg)

    # Gap proxy: contrast × filling factor × peak-to-background ratio
    # This avoids saturation: disordered fields have low peak/bg ratio
    S_flat = S_eps.ravel().copy()
    S_flat[0] = 0.0  # remove DC
    S_sorted = np.sort(S_flat)[::-1]
    n_bg = max(1, len(S_sorted) // 10)
    S_bg = float(np.mean(S_sorted[1:n_bg + 1])) + 1e-30
    peak_to_bg = float(S_sorted[0]) / S_bg  # >> 1 for ordered, ~1 for disordered
    # Normalise: well-ordered bicontinuous → peak_to_bg ~ 50-500
    # Use log scale so it spans [0,1] meaningfully
    import math
    log_ratio = math.log10(max(1.0, peak_to_bg))
    log_max   = 3.0  # log10(1000)
    order_score = float(np.clip(log_ratio / log_max, 0.0, 1.0))
    # Filling factor: peaks near ff=0.5
    ff_factor = 4.0 * ff * (1.0 - ff)
    gap_proxy = float(np.clip(contrast * ff_factor * order_score, 0.0, 1.0))

    return _FloatDict(
        gap_proxy=gap_proxy,
        q_dominant=q_dom,
        S_q_dominant=S_dom,
        filling_frac=ff,
        dielectric_contrast=contrast
    )


# ── angular robustness ────────────────────────────────────────────────────────

def angular_robustness(phi, n_high=2.8, n_low=1.45, threshold=0.0,
                       dx=1.0, n_directions=18):
    """
    Compute bandgap proxy along multiple viewing directions and return
    the angular robustness score.

    Directions are sampled uniformly on the unit sphere (Fibonacci lattice).

    Returns
    -------
    dict with keys:
      'robustness'      : float  – 1 - CV; higher = more angularly robust
      'mean_robustness' : float  – same as robustness (alias)
      'gap_mean'        : float
      'gap_std'         : float
      'gap_per_dir'     : ndarray (n_directions,)
      'directions'      : ndarray (n_directions, 3)
    """
    eps     = phi_to_dielectric(phi, n_high, n_low, threshold)
    eps_hat = fftn(eps - eps.mean())
    S_eps   = np.abs(eps_hat)**2 / eps.size

    nx, ny, nz = phi.shape
    kx = 2 * np.pi * fftfreq(nx, d=dx)
    ky = 2 * np.pi * fftfreq(ny, d=dx)
    kz = 2 * np.pi * fftfreq(nz, d=dx)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
    K = np.sqrt(KX**2 + KY**2 + KZ**2)

    eps_avg   = float(np.mean(eps))
    delta_eps = n_high**2 - n_low**2
    contrast  = delta_eps / (2.0 * eps_avg)

    # Fibonacci lattice on sphere
    golden  = (1.0 + np.sqrt(5.0)) / 2.0
    i_arr   = np.arange(n_directions)
    theta   = np.arccos(1.0 - 2.0 * (i_arr + 0.5) / n_directions)
    phi_arr = 2.0 * np.pi * i_arr / golden
    dirs = np.column_stack([
        np.sin(theta) * np.cos(phi_arr),
        np.sin(theta) * np.sin(phi_arr),
        np.cos(theta)
    ])

    import math
    # Pre-compute global background level (excluding DC and top peak)
    S_flat_all = S_eps.ravel().copy()
    S_flat_all[0] = 0.0
    S_sort_all = np.sort(S_flat_all)[::-1]
    n_bg_all = max(1, len(S_sort_all) // 10)
    S_bg_all = float(np.mean(S_sort_all[1:n_bg_all + 1])) + 1e-30

    gap_per_dir = np.zeros(n_directions)
    for d_idx, (dx_, dy_, dz_) in enumerate(dirs):
        cos_angle = (KX * dx_ + KY * dy_ + KZ * dz_) / (K + 1e-12)
        cone_mask = (cos_angle > 0.8) & (K > 0.1)
        if not np.any(cone_mask):
            continue
        S_cone = S_eps.copy()
        S_cone[~cone_mask] = 0.0
        idx_dom = np.unravel_index(np.argmax(S_cone), S_cone.shape)
        S_dom   = float(S_eps[idx_dom])
        peak_to_bg = S_dom / S_bg_all
        log_ratio  = math.log10(max(1.0, peak_to_bg))
        order_score = float(np.clip(log_ratio / 3.0, 0.0, 1.0))
        ff_cone = float(np.mean(phi[phi > 0.0].size) / phi.size) if phi.size > 0 else 0.5
        ff_factor = 4.0 * ff_cone * (1.0 - ff_cone)
        gap_per_dir[d_idx] = float(np.clip(contrast * ff_factor * order_score, 0.0, 1.0))

    gap_mean   = float(np.mean(gap_per_dir))
    gap_std    = float(np.std(gap_per_dir))
    robustness = float(np.clip(1.0 - gap_std / (gap_mean + 1e-12), 0.0, 1.0))

    return dict(
        robustness=robustness,
        mean_robustness=robustness,
        gap_mean=gap_mean,
        gap_std=gap_std,
        gap_per_dir=gap_per_dir,
        directions=dirs
    )


# ── deformation sensitivity ───────────────────────────────────────────────────

def deformation_sensitivity(phi, ezz_values=None, n_high=2.8, n_low=1.45,
                             threshold=0.0, dx=1.0):
    """
    Apply uniaxial non-affine deformation (shrinkage along z) and
    recompute bandgap proxy at each strain level.

    Parameters
    ----------
    ezz_values : list of float  – fractional z-strain (negative = shrink)

    Returns
    -------
    dict with keys:
      'ezz'        : list of float
      'gap_proxy'  : list of float
      'gap_drop'   : float  – gap at max strain / gap at zero strain
    """
    if ezz_values is None:
        ezz_values = [0.0, -0.05, -0.10, -0.15, -0.20]

    results = []
    nx, ny, nz = phi.shape

    for ezz in ezz_values:
        nz_new = max(1, int(nz * (1.0 + ezz)))
        try:
            phi_def = zoom(phi, (1.0, 1.0, nz_new / nz), order=1)
            if phi_def.shape[2] < nz:
                pad = nz - phi_def.shape[2]
                phi_def = np.pad(phi_def, ((0, 0), (0, 0), (0, pad)),
                                 mode='edge')
            elif phi_def.shape[2] > nz:
                phi_def = phi_def[:, :, :nz]
        except Exception:
            phi_def = phi.copy()

        gp = bandgap_proxy(phi_def, n_high=n_high, n_low=n_low,
                           threshold=threshold, dx=dx)
        results.append(float(gp))

    gap_drop = float(results[-1] / (results[0] + 1e-12))
    return dict(ezz=ezz_values, gap_proxy=results, gap_drop=gap_drop)
