"""Full ordering test: 32^3, 3000 steps, ETD1."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from dynamics.phase_field import PhaseFieldSolver, gyroid_level_set, structure_factor_1d

solver = PhaseFieldSolver(nx=32, ny=32, nz=32, nsteps=3000, dt=1.0, seed=42)
snaps, hist = solver.run(save_every=300, verbose=True)

phi = solver.phi_final
print(f"\nphi_final: min={phi.min():.3f}, max={phi.max():.3f}, std={phi.std():.4f}")

# Quick visualisation
cmap = LinearSegmentedColormap.from_list(
    'phi', ['#1a3a6b', '#4a90d9', '#f5f5f5', '#e07b39', '#8b1a1a'])

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for i, ax in enumerate(axes):
    sl = phi[:, :, i * phi.shape[2] // 3]
    ax.imshow(sl, cmap=cmap, vmin=-1, vmax=1, aspect='equal')
    ax.set_title(f'z-slice {i}')
    ax.axis('off')
fig.suptitle(f'32³ ETD1 test — std={phi.std():.3f}')
fig.tight_layout()
fig.savefig('test_full_slices.png', dpi=150)
print("Saved test_full_slices.png")

# Structure factor
q, S = structure_factor_1d(phi)
q_peak = q[np.argmax(S)]
print(f"q_peak = {q_peak:.4f}  (expected ~{2*np.pi/16:.4f})")
print(f"lambda = {2*np.pi/q_peak:.1f} grid points")
