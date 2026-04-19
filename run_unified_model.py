"""
run_unified_model.py
====================
Main script: runs all simulations and generates the unified figure.
Designed to be run directly (not via nbconvert) for reliability.

Usage:
  cd /home/ubuntu/constraint-filter-gyroid
  python run_unified_model.py

Outputs:
  figures/unified_constraint_gyroid_model.png  — main figure
  figures/curvature_loading_sweep.png          — sweep figure
  figures/morphology_outcome_space.png         — outcome space
  figures/gyroid_level_set_reference.png       — gyroid template
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')

from dynamics.phase_field import (
    PhaseFieldSolver, gyroid_level_set,
    euler_proxy, gyroid_similarity, structure_factor_1d
)
from optics.optical_filter import (
    bandgap_proxy, angular_robustness, deformation_sensitivity,
    phi_to_dielectric
)
from schedulers.sweep import (
    run_schedule_comparison, curvature_loading_sweep
)

FIGDIR = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(FIGDIR, exist_ok=True)

# ── Matplotlib style ──────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

CMAP_PHI = LinearSegmentedColormap.from_list(
    'phi', ['#1a3a6b', '#4a90d9', '#f5f5f5', '#e07b39', '#8b1a1a'])

SCHED_LABELS = {
    'A_staged':       'Schedule A\n(Explore→Bias→Lock)',
    'A_staged+topo':  'Schedule A+Topo\n(+Topology bias)',
    'B_wrong_order':  'Schedule B\n(Bias→Explore→Lock)',
    'C_static':       'Schedule C\n(Static)',
}
COLORS = {
    'A_staged':       '#1a6faf',
    'A_staged+topo':  '#0d9e6e',
    'B_wrong_order':  '#e07b39',
    'C_static':       '#c0392b',
}


# ════════════════════════════════════════════════════════════════════════════
# STEP 1: Run schedule comparison
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("STEP 1: Schedule comparison (4 schedules × 32³ × 2000 steps)")
print("="*65)
sched_results = run_schedule_comparison(
    nx=32, nsteps=2000, dt=1.0, seed=42,
    r_explore=0.05, r_bias=0.15,
    verbose=True
)
sched_names = list(sched_results.keys())
print("\nSchedule comparison complete.")


# ════════════════════════════════════════════════════════════════════════════
# STEP 2: Curvature-loading sweep
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("STEP 2: Curvature-loading sweep (5 P values × 32³ × 2000 steps)")
print("="*65)
curv_results = curvature_loading_sweep(
    P_values=[0.0, 0.25, 0.5, 0.75, 1.0],
    nx=32, nsteps=2000, dt=1.0, seed=42,
    r_explore=0.05, r_bias_max=0.20,
    verbose=True
)
print("\nCurvature sweep complete.")


# ════════════════════════════════════════════════════════════════════════════
# STEP 3: Deformation sensitivity
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("STEP 3: Deformation sensitivity")
print("="*65)
deform_results = {}
for name in sched_names:
    phi = sched_results[name]['phi_final']
    dr = deformation_sensitivity(
        phi,
        ezz_values=[0.0, -0.05, -0.10, -0.15, -0.20, -0.25, -0.30],
        n_high=2.8, n_low=1.45
    )
    deform_results[name] = dr
    print(f"  {name:22s}: gap_drop={dr['gap_drop']:.4f}")


# ════════════════════════════════════════════════════════════════════════════
# STEP 4: Structure factors
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("STEP 4: Structure factors")
print("="*65)
sf_results = {}
for name in sched_names:
    q, S = structure_factor_1d(sched_results[name]['phi_final'])
    sf_results[name] = (q, S)
    q_peak = q[np.argmax(S)] if np.any(S > 0) else 0.0
    lam = 2 * np.pi / q_peak if q_peak > 1e-4 else np.nan
    print(f"  {name:22s}: q_peak={q_peak:.4f}  lambda={lam:.1f}")


# ════════════════════════════════════════════════════════════════════════════
# STEP 5: Print summary table
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("SUMMARY TABLE")
print("="*65)
print(f"{'Schedule':<22} {'GS_final':>10} {'Euler':>10} "
      f"{'Gap_proxy':>10} {'Robustness':>12} {'Gap_drop':>10}")
print("-" * 80)
for name in sched_names:
    res  = sched_results[name]
    hist = res['history']
    gs_f = hist[-1][3] if hist else 0.0
    eu_f = hist[-1][2] if hist else 0.0
    gap  = res['gap_proxy']
    rob  = res['robustness']
    gd   = deform_results[name]['gap_drop']
    print(f"{name:<22} {gs_f:>10.4f} {eu_f:>10.5f} "
          f"{float(gap):>10.4f} {rob:>12.4f} {gd:>10.4f}")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 1: Main unified figure
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("Generating Figure 1: Unified model")
print("="*65)

fig = plt.figure(figsize=(18, 22))
fig.patch.set_facecolor('white')

gs_outer = gridspec.GridSpec(4, 1, figure=fig,
                              height_ratios=[0.55, 1.4, 1.2, 1.4],
                              hspace=0.50)

# ── Row 0: Pipeline schematic ─────────────────────────────────────────────
ax_pipe = fig.add_subplot(gs_outer[0])
ax_pipe.set_xlim(0, 10)
ax_pipe.set_ylim(0, 1)
ax_pipe.axis('off')

stages = [
    (0.35,  'Random\ninitial\nstate',              '#aaaaaa'),
    (2.05,  'Stage 1\nExploration\n(length-scale)', '#5b9bd5'),
    (3.75,  'Stage 2\nCurvature\nbias (r↑)',        '#70ad47'),
    (5.45,  'Stage 3\nLock-in /\nDeposition',       '#ffc000'),
    (7.15,  'Optical\nFilter\n(angular)',            '#ed7d31'),
    (8.85,  'Gyroid\nSurvivor',                     '#c00000'),
]
for x, label, color in stages:
    ax_pipe.add_patch(plt.Rectangle((x - 0.65, 0.12), 1.30, 0.76,
                                     facecolor=color, alpha=0.88,
                                     edgecolor='white', linewidth=1.5,
                                     zorder=2))
    ax_pipe.text(x, 0.50, label, ha='center', va='center',
                 fontsize=8.5, fontweight='bold', color='white', zorder=3)

for i in range(len(stages) - 1):
    x1 = stages[i][0] + 0.65
    x2 = stages[i + 1][0] - 0.65
    ax_pipe.annotate('', xy=(x2, 0.50), xytext=(x1, 0.50),
                     arrowprops=dict(arrowstyle='->', color='#333333',
                                     lw=2.0), zorder=4)

ax_pipe.set_title('Unified Model: Constraint Filtering → Gyroid Selection',
                  fontsize=14, fontweight='bold', pad=10)
ax_pipe.text(-0.06, 1.05, 'A', transform=ax_pipe.transAxes,
             fontsize=15, fontweight='bold', va='top')

# ── Row 1: Morphology slices ──────────────────────────────────────────────
gs_row1 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[1],
                                            wspace=0.06)
for col, name in enumerate(sched_names):
    ax = fig.add_subplot(gs_row1[col])
    phi = sched_results[name]['phi_final']
    mid = phi.shape[2] // 2
    vmax = max(0.1, np.percentile(np.abs(phi), 98))
    im = ax.imshow(phi[:, :, mid], cmap=CMAP_PHI,
                   vmin=-vmax, vmax=vmax,
                   interpolation='bilinear', aspect='equal')
    ax.set_title(SCHED_LABELS[name], fontsize=8.5, pad=4,
                 color=COLORS[name], fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])

    hist = sched_results[name]['history']
    gs_val = hist[-1][3] if hist else 0.0
    std_val = np.std(phi)
    ax.text(0.03, 0.97, f'GS={gs_val:.3f}\nstd={std_val:.3f}',
            transform=ax.transAxes, fontsize=7.5, color='white',
            va='top', bbox=dict(facecolor='black', alpha=0.55, pad=2))

    if col == 0:
        ax.set_ylabel('z-slice (mid)', fontsize=9)
        ax.text(-0.18, 1.05, 'B', transform=ax.transAxes,
                fontsize=15, fontweight='bold', va='top')

# Shared colorbar
cbar_ax = fig.add_axes([0.92, 0.60, 0.012, 0.13])
sm = plt.cm.ScalarMappable(cmap=CMAP_PHI,
                            norm=plt.Normalize(vmin=-1, vmax=1))
sm.set_array([])
cb = fig.colorbar(sm, cax=cbar_ax)
cb.set_label('ψ(r)', fontsize=8)
cb.ax.tick_params(labelsize=7)

# ── Row 2: Free energy + Gyroid similarity ────────────────────────────────
gs_row2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[2],
                                            wspace=0.38)
ax_fe = fig.add_subplot(gs_row2[0])
ax_gs = fig.add_subplot(gs_row2[1])

for name in sched_names:
    hist = sched_results[name]['history']
    if not hist:
        continue
    steps  = [h[0] for h in hist]
    F_arr  = [h[1] for h in hist]
    gs_arr = [h[3] for h in hist]
    lbl = SCHED_LABELS[name].replace('\n', ' ')
    ax_fe.plot(steps, F_arr,  color=COLORS[name], lw=2.0, label=lbl)
    ax_gs.plot(steps, gs_arr, color=COLORS[name], lw=2.0, label=lbl)

# Stage boundary lines
for ax in [ax_fe, ax_gs]:
    ylo, yhi = ax.get_ylim()
    for frac, lbl in [(0.35, 'bias'), (0.70, 'lock')]:
        xv = frac * 3000
        ax.axvline(xv, color='gray', ls='--', lw=0.9, alpha=0.6)
        ax.text(xv, yhi, lbl, fontsize=7.5, color='gray',
                ha='center', va='bottom')

ax_fe.set_xlabel('Time step', fontsize=10)
ax_fe.set_ylabel('Free energy F', fontsize=10)
ax_fe.set_title('Free Energy Evolution', fontsize=11, fontweight='bold')
ax_fe.legend(fontsize=7.5, loc='upper right')
ax_fe.text(-0.14, 1.05, 'C', transform=ax_fe.transAxes,
           fontsize=15, fontweight='bold', va='top')

ax_gs.set_xlabel('Time step', fontsize=10)
ax_gs.set_ylabel('Gyroid similarity', fontsize=10)
ax_gs.set_title('Gyroid Similarity Score', fontsize=11, fontweight='bold')
ax_gs.axhline(0.0, color='black', lw=0.5, ls=':')
ax_gs.legend(fontsize=7.5, loc='lower right')
ax_gs.text(-0.14, 1.05, 'D', transform=ax_gs.transAxes,
           fontsize=15, fontweight='bold', va='top')

# ── Row 3: Structure factor + Angular robustness + Deformation ────────────
gs_row3 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[3],
                                            wspace=0.42)
ax_sf  = fig.add_subplot(gs_row3[0])
ax_ang = fig.add_subplot(gs_row3[1], projection='polar')
ax_def = fig.add_subplot(gs_row3[2])

# Structure factors
for name in sched_names:
    q, S = sf_results[name]
    S_norm = S / (S.max() + 1e-12)
    ax_sf.plot(q, S_norm, color=COLORS[name], lw=1.8,
               label=SCHED_LABELS[name].replace('\n', ' '))
ax_sf.set_xlabel('Wavenumber q (rad/dx)', fontsize=10)
ax_sf.set_ylabel('S(q) / S_max', fontsize=10)
ax_sf.set_title('Structure Factor S(q)', fontsize=11, fontweight='bold')
ax_sf.set_xlim(0, np.pi)
ax_sf.legend(fontsize=7.5)
ax_sf.text(-0.14, 1.05, 'E', transform=ax_sf.transAxes,
           fontsize=15, fontweight='bold', va='top')

# Angular robustness polar
for name in sched_names:
    ang_res = sched_results[name]['ang_result']
    dirs    = ang_res['directions']
    gaps    = ang_res['gap_per_dir']
    theta_v = np.arctan2(dirs[:, 1], dirs[:, 0])
    ax_ang.scatter(theta_v, gaps, color=COLORS[name], s=28, alpha=0.85,
                   label=SCHED_LABELS[name].replace('\n', ' '))

ax_ang.set_title('Angular Bandgap\nRobustness', fontsize=10,
                  fontweight='bold', pad=14)
ax_ang.set_rlabel_position(45)
ax_ang.tick_params(labelsize=7)
ax_ang.text(-0.22, 1.12, 'F', transform=ax_ang.transAxes,
            fontsize=15, fontweight='bold', va='top')

# Deformation sensitivity
ezz_pct = [e * 100 for e in deform_results[sched_names[0]]['ezz']]
for name in sched_names:
    dr   = deform_results[name]
    gaps = np.array(dr['gap_proxy'], dtype=float)
    g0   = gaps[0] + 1e-12
    ax_def.plot(ezz_pct, gaps / g0,
                color=COLORS[name], lw=2.0, marker='o', ms=5,
                label=SCHED_LABELS[name].replace('\n', ' '))

ax_def.axhline(0.5, color='gray', ls='--', lw=0.8, alpha=0.7,
               label='50% threshold')
ax_def.set_xlabel('Uniaxial strain ε_zz (%)', fontsize=10)
ax_def.set_ylabel('Relative bandgap proxy', fontsize=10)
ax_def.set_title('Deformation Sensitivity\n(Optical Filter)',
                  fontsize=11, fontweight='bold')
ax_def.legend(fontsize=7.5)
ax_def.set_ylim(0, 1.3)
ax_def.text(-0.14, 1.05, 'G', transform=ax_def.transAxes,
            fontsize=15, fontweight='bold', va='top')

# ── Caption ───────────────────────────────────────────────────────────────
fig.text(
    0.5, 0.005,
    'Fig. X | Unified computational model of constraint filtering → gyroid selection. '
    '(A) Pipeline: staged developmental constraints progressively restrict morphology space. '
    '(B) Final morphology slices (z-midplane) for four constraint schedules on identical '
    'initial conditions. GS = gyroid similarity score; std = field amplitude. '
    '(C) Free energy evolution. (D) Gyroid similarity score over time. '
    '(E) Spherically-averaged structure factors. '
    '(F) Angular bandgap robustness (polar). '
    '(G) Deformation sensitivity: relative bandgap proxy under uniaxial strain.',
    ha='center', va='bottom', fontsize=8, style='italic',
    wrap=True
)

out1 = os.path.join(FIGDIR, 'unified_constraint_gyroid_model.png')
fig.savefig(out1, dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f"Saved: {out1}")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 2: Curvature-loading sweep
# ════════════════════════════════════════════════════════════════════════════
print("\nGenerating Figure 2: Curvature-loading sweep")

P_vals    = [r['P'] for r in curv_results]
gap_vals  = [float(r['gap_proxy']) for r in curv_results]
lam_vals  = [r['lambda_peak'] for r in curv_results]
rob_vals  = [r['robustness'] for r in curv_results]
gs_vals   = [r['gs_final'] for r in curv_results]

fig2, axes2 = plt.subplots(1, 4, figsize=(16, 4.5))
fig2.patch.set_facecolor('white')

cmap_P = plt.cm.viridis
colors_P = [cmap_P(i / max(1, len(P_vals) - 1)) for i in range(len(P_vals))]

# Panel A: morphology slices at P=0 and P=1
for idx, cr in enumerate([curv_results[0], curv_results[-1]]):
    phi = cr['phi_final']
    mid = phi.shape[2] // 2
    vmax = max(0.1, np.percentile(np.abs(phi), 98))
    axes2[0].imshow(phi[:, :, mid],
                    cmap=CMAP_PHI, vmin=-vmax, vmax=vmax,
                    extent=[idx * 52, idx * 52 + 48, 0, 48],
                    aspect='equal')
    axes2[0].text(idx * 52 + 24, -5, f'P={cr["P"]:.2f}',
                  ha='center', fontsize=10, fontweight='bold')
axes2[0].set_xlim(-2, 102)
axes2[0].set_ylim(-10, 52)
axes2[0].axis('off')
axes2[0].set_title('Morphology: P=0 vs P=1', fontsize=11, fontweight='bold')

# Panel B: gap proxy vs P
axes2[1].plot(P_vals, gap_vals, 'o-', color='#1a6faf', lw=2, ms=7)
axes2[1].set_xlabel('Protein loading P', fontsize=11)
axes2[1].set_ylabel('Bandgap proxy', fontsize=11)
axes2[1].set_title('Optical Response\nvs Curvature Loading', fontsize=11,
                    fontweight='bold')
axes2[1].set_xlim(-0.05, 1.05)

# Panel C: characteristic length scale vs P
lam_clean = [l if np.isfinite(l) else np.nan for l in lam_vals]
axes2[2].plot(P_vals, lam_clean, 's-', color='#0d9e6e', lw=2, ms=7)
axes2[2].set_xlabel('Protein loading P', fontsize=11)
axes2[2].set_ylabel('Characteristic length λ (dx)', fontsize=11)
axes2[2].set_title('Length Scale\nvs Curvature Loading', fontsize=11,
                    fontweight='bold')
axes2[2].set_xlim(-0.05, 1.05)

# Panel D: gyroid similarity vs P
axes2[3].plot(P_vals, gs_vals, 'D-', color='#c0392b', lw=2, ms=7)
axes2[3].set_xlabel('Protein loading P', fontsize=11)
axes2[3].set_ylabel('Gyroid similarity', fontsize=11)
axes2[3].set_title('Gyroid Similarity\nvs Curvature Loading', fontsize=11,
                    fontweight='bold')
axes2[3].axhline(0.0, color='gray', ls=':', lw=0.8)
axes2[3].set_xlim(-0.05, 1.05)

for ax in axes2[1:]:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

for i, ax in enumerate(axes2):
    ax.text(-0.12, 1.05, chr(65 + i), transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top')

fig2.suptitle(
    'Curvature-Loading Sweep: Protein loading P tunes morphology and optical response',
    fontsize=12, fontweight='bold', y=1.02)
fig2.tight_layout()

out2 = os.path.join(FIGDIR, 'curvature_loading_sweep.png')
fig2.savefig(out2, dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig2)
print(f"Saved: {out2}")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 3: Morphology outcome space
# ════════════════════════════════════════════════════════════════════════════
print("\nGenerating Figure 3: Morphology outcome space")

fig3, ax3 = plt.subplots(figsize=(7, 6))
fig3.patch.set_facecolor('white')

for name in sched_names:
    res  = sched_results[name]
    hist = res['history']
    gs_f = hist[-1][3] if hist else 0.0
    rob  = res['robustness']
    lbl  = SCHED_LABELS[name].replace('\n', ' ')
    ax3.scatter(gs_f, rob, s=220, color=COLORS[name], zorder=5,
                edgecolors='black', linewidths=0.8, label=lbl)
    ax3.annotate(lbl, (gs_f, rob), textcoords='offset points',
                 xytext=(8, 4), fontsize=8, color=COLORS[name])

# Shade the "gyroid survivor" region
from matplotlib.patches import Ellipse
ell = Ellipse((0.55, 0.75), width=0.80, height=0.45,
               facecolor='#0d9e6e', alpha=0.12,
               edgecolor='#0d9e6e', linestyle='--', linewidth=1.5, zorder=1)
ax3.add_patch(ell)
ax3.text(0.55, 1.00, 'Gyroid\nsurvivors', ha='center', fontsize=9,
         color='#0d9e6e', style='italic')

ax3.set_xlabel('Gyroid similarity score', fontsize=12)
ax3.set_ylabel('Angular robustness', fontsize=12)
ax3.set_title(
    'Morphology Outcome Space\n'
    '(constraint filtering narrows accessible region)',
    fontsize=12, fontweight='bold')
ax3.set_xlim(-0.30, 1.05)
ax3.set_ylim(-0.1, 1.15)
ax3.axhline(0.0, color='gray', lw=0.5, ls=':')
ax3.axvline(0.0, color='gray', lw=0.5, ls=':')
ax3.legend(fontsize=8.5, loc='lower left')
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

out3 = os.path.join(FIGDIR, 'morphology_outcome_space.png')
fig3.savefig(out3, dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig3)
print(f"Saved: {out3}")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 4: Gyroid level-set reference
# ════════════════════════════════════════════════════════════════════════════
print("\nGenerating Figure 4: Gyroid level-set reference")

fig4, axes4 = plt.subplots(1, 3, figsize=(12, 4))
fig4.patch.set_facecolor('white')

g = gyroid_level_set(64, 64, 64, a=64.0)
g_n = g / np.max(np.abs(g))

slices = [g_n[:, :, 32], g_n[:, 32, :], g_n[32, :, :]]
titles = ['xy-plane (z=0.5)', 'xz-plane (y=0.5)', 'yz-plane (x=0.5)']

for ax, sl, title in zip(axes4, slices, titles):
    im = ax.imshow(sl, cmap=CMAP_PHI, vmin=-1, vmax=1,
                   interpolation='bilinear', aspect='equal')
    ax.contour(sl, levels=[0.0], colors='white', linewidths=1.5, alpha=0.9)
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])

fig4.colorbar(im, ax=axes4[-1], fraction=0.04, pad=0.04,
              label='Level-set value')
fig4.suptitle('Analytical Single-Gyroid Level Set (topology target)',
              fontsize=12, fontweight='bold')
fig4.tight_layout()

out4 = os.path.join(FIGDIR, 'gyroid_level_set_reference.png')
fig4.savefig(out4, dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig4)
print(f"Saved: {out4}")


print("\n" + "="*65)
print("ALL FIGURES GENERATED SUCCESSFULLY")
print("="*65)
for p in [out1, out2, out3, out4]:
    size = os.path.getsize(p) / 1024
    print(f"  {os.path.basename(p):<50s} {size:6.0f} KB")
