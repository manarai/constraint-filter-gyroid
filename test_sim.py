"""Quick diagnostic test of the phase-field solver."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
from dynamics.phase_field import PhaseFieldSolver, gyroid_level_set, euler_proxy, gyroid_similarity

print("Testing PhaseFieldSolver on 32^3 grid, 500 steps...")

solver = PhaseFieldSolver(nx=32, ny=32, nz=32, nsteps=500, seed=42)
snaps, hist = solver.run(save_every=100, verbose=True)

print(f"\nSnapshots: {len(snaps)}")
print(f"History entries: {len(hist)}")
if hist:
    print(f"Last history: step={hist[-1][0]}, F={hist[-1][1]:.4f}, euler={hist[-1][2]:.4f}, gs={hist[-1][3]:.4f}")

phi = solver.phi_final
print(f"\nphi_final: min={phi.min():.3f}, max={phi.max():.3f}, mean={phi.mean():.4f}")
print(f"phi_final shape: {phi.shape}")

# Test observables
ep = euler_proxy(phi)
print(f"euler_proxy: {ep:.6f}")

g = gyroid_level_set(32, 32, 32, a=32.0)
g_norm = g / np.max(np.abs(g))
phi_g = np.tanh(g_norm / 0.3)
gs = gyroid_similarity(phi, phi_g)
print(f"gyroid_similarity: {gs:.4f}")

print("\nDiagnostic PASSED")
