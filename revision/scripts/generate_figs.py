"""Render seven snapshot plots from the supplied, embedded summary arrays.

This CLI does not load data/checkpoints or recompute metrics, confidence
intervals, significance corrections, latency, or gate weights. All numerical
arrays are retained as supplied and require verification against raw results.
Two later layout-refinement blocks overwrite earlier versions of two plots.
Existing PNGs with matching names in --output-dir are overwritten.
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    '--output-dir', type=Path,
    default=Path(__file__).resolve().parents[1] / 'outputs' / 'figures',
    help='Destination for seven PNG snapshots (created if missing).',
)
OUT_DIR = parser.parse_args().output_dir.expanduser().resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)
print('Rendering embedded snapshots only; no experimental statistics are recomputed.')

# ---------------------------------------------------------
# 1. fig1_main_bars.png: All 11 Fair-Comparison Methods
# ---------------------------------------------------------
methods_11 = [
    'CNNDetect', 'FreqNet', 'UnivFD-CLIP', 'NPR', 'FatFormer',
    'RINE', 'AIDE', 'SAFE*', 'CO-SPY*', 'FSD*', 'Proposed (MSAF)'
]
aigc_11  = [0.8999, 0.7806, 0.9508, 0.8375, 0.9500, 0.9503, 0.9040, 0.6472, 0.9048, 0.9452, 0.9538]
cospy_11 = [0.9220, 0.7373, 0.9645, 0.7825, 0.9557, 0.9564, 0.9074, 0.5468, 0.8921, 0.9055, 0.9652]
df_11    = [0.8247, 0.6541, 0.8652, 0.6746, 0.9002, 0.9191, 0.6873, 0.5208, 0.7926, 0.8972, 0.9202]

fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=300)
x = np.arange(len(methods_11))
w = 0.26

ax.axvspan(9.55, 10.45, color='#fde8e4', alpha=0.7, zorder=0)
b1 = ax.bar(x - w, aigc_11, width=w, color='#1b4f72', edgecolor='white', linewidth=0.6, label='AIGCDetectBench', zorder=3)
b2 = ax.bar(x,     cospy_11, width=w, color='#4a86b8', edgecolor='white', linewidth=0.6, label='CO-SPYBench', zorder=3)
b3 = ax.bar(x + w, df_11,    width=w, color='#9ec3e6', edgecolor='white', linewidth=0.6, label='DFBench', zorder=3)

for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.006, f'{h:.3f}',
                ha='center', va='bottom', fontsize=7.5, color='#222222')

ax.text(10, 1.025, 'Proposed', ha='center', va='center', fontsize=10, fontweight='bold', color='#c0392b')
ax.set_ylim(0.48, 1.05)
ax.set_ylabel('AUC', fontsize=11)
ax.set_title('Fair-comparison group: 11 methods under unified 60K aide_train protocol', fontsize=12.5, fontweight='bold', pad=12)
ax.set_xticks(x)
ax.set_xticklabels(methods_11, rotation=18, ha='right', fontsize=9.5)
ax.grid(axis='y', linestyle='-', alpha=0.25, zorder=1)
ax.grid(axis='x', linestyle='-', alpha=0.15, zorder=1)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(loc='lower right', ncol=3, frameon=True, fontsize=9.5)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig1_main_bars.png', dpi=300)
plt.close()

# ---------------------------------------------------------
# 2. fig10_auc_vs_ece.png: 16 methods (10 Fair + 5 Ref + Ours)
# ---------------------------------------------------------
# Fair comparison group (10 baselines) + Ours
fair_pts = {
    'CNNDetect':   (0.0723, 0.8999),
    'FreqNet':     (0.1010, 0.7806),
    'UnivFD-CLIP': (0.0166, 0.9508),
    'NPR':         (0.1382, 0.8375),
    'FatFormer':   (0.1043, 0.9500),
    'RINE':        (0.0458, 0.9503),
    'AIDE':        (0.0785, 0.9040),
    'SAFE*':       (0.0394, 0.6472),
    'CO-SPY*':     (0.0797, 0.9048),
    'FSD*':        (0.0745, 0.9452),
}
ref_pts = {
    'C2P-CLIP':      (0.1258, 0.8120),
    'SPAI':          (0.2455, 0.8632),
    'OMAT-RN50':     (0.1355, 0.7257),
    'DINOv3-Linear': (0.1920, 0.8547),
    'OmniAID-DINO':  (0.3150, 0.9655),
}
ours_pt = (0.0356, 0.9538)

fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=300)
ax.axvspan(0.0, 0.05, ymin=(0.94-0.60)/(1.0-0.60), ymax=1.0, color='#d5e8d4', alpha=0.45, zorder=1)
ax.text(0.004, 0.985, 'Ideal zone\n(AUC >= 0.94, ECE <= 0.05)', fontsize=9, fontweight='bold', color='#2e6b34', va='top')

fx = [v[0] for v in fair_pts.values()]
fy = [v[1] for v in fair_pts.values()]
rx = [v[0] for v in ref_pts.values()]
ry = [v[1] for v in ref_pts.values()]

ax.scatter(fx, fy, s=85, c='#2471a3', marker='o', edgecolors='white', linewidth=0.8, label='Fair-comparison baselines (10, unified 60K)', zorder=3)
ax.scatter(rx, ry, s=95, c='#a2d2d0', marker='s', edgecolors='#444444', linewidth=1.0, label='Reference baselines (5, author weights)', zorder=3)
ax.scatter([ours_pt[0]], [ours_pt[1]], s=300, c='#d9481e', marker='*', edgecolors='black', linewidth=1.1, label='Proposed (MSAF, unified 60K)', zorder=5)

offsets = {
    'UnivFD-CLIP': (-0.015, 0.008),
    'RINE':        (0.006, -0.006),
    'FatFormer':   (0.006, 0.006),
    'FSD*':        (0.006, -0.004),
    'AIDE':        (-0.010, 0.009),
    'CO-SPY*':     (0.007, 0.002),
    'CNNDetect':   (0.007, -0.010),
    'NPR':         (0.007, -0.002),
    'FreqNet':     (0.007, 0.005),
    'SAFE*':       (0.007, 0.002),
    'C2P-CLIP':    (0.007, -0.002),
    'SPAI':        (0.007, -0.002),
    'OMAT-RN50':   (0.007, -0.002),
    'DINOv3-Linear': (-0.072, 0.003),
    'OmniAID-DINO':  (-0.015, -0.016),
}
for name, (px, py) in {**fair_pts, **ref_pts}.items():
    dx, dy = offsets.get(name, (0.006, 0.003))
    ax.text(px + dx, py + dy, name, fontsize=8.8, color='#222222', zorder=4)

ax.text(ours_pt[0] - 0.002, ours_pt[1] + 0.012, 'Proposed (MSAF)', fontsize=9.5, fontweight='bold', color='#b03010', ha='center', zorder=6)

ax.set_xlim(-0.01, 0.42)
ax.set_ylim(0.62, 1.005)
ax.set_xlabel('ECE-binary (lower is better)', fontsize=11)
ax.set_ylabel('AUC (higher is better)', fontsize=11)
ax.set_title('Discrimination-Calibration Trade-off on AIGCDetectBench (16 methods)', fontsize=12.5, fontweight='bold', pad=10)
ax.grid(True, linestyle='-', alpha=0.2, zorder=0)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(loc='lower right', frameon=True, fontsize=9.5)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig10_auc_vs_ece.png', dpi=300)
plt.close()

# ---------------------------------------------------------
# 3. fig7_forest.png: Include UnivFD-CLIP + all 7 fair baselines
# ---------------------------------------------------------
comparisons = ['vs CNNDetect', 'vs CO-SPY*', 'vs AIDE', 'vs FSD*', 'vs FatFormer', 'vs RINE', 'vs UnivFD-CLIP']
# diffs = MSAF (0.9538, 0.9652, 0.9202) - baseline
diffs_aigc  = [0.0539, 0.0490, 0.0498, 0.0086, 0.0038, 0.0036, 0.0030]
ci_aigc     = [0.0021, 0.0020, 0.0019, 0.0013, 0.0011, 0.0010, 0.0011]
sig_aigc    = ['***',  '***',  '***',  '***',  '***',  '***',  '***']

diffs_cospy = [0.0431, 0.0731, 0.0578, 0.0597, 0.0094, 0.0088, 0.0007]
ci_cospy    = [0.0032, 0.0038, 0.0035, 0.0035, 0.0018, 0.0017, 0.0015]
sig_cospy   = ['***',  '***',  '***',  '***',  '***',  '***',  'n.s.']

diffs_df    = [0.0955, 0.1276, 0.2328, 0.0230, 0.0199, 0.0011, 0.0550]
ci_df       = [0.0041, 0.0045, 0.0052, 0.0029, 0.0027, 0.0018, 0.0036]
sig_df      = ['***',  '***',  '***',  '***',  '***',  'n.s.', '***']

fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), dpi=300, sharey=True)
datasets_f = [
    ('(A.1) AIGCDetectBench', diffs_aigc, ci_aigc, sig_aigc, (-0.015, 0.082)),
    ('(A.2) CO-SPYBench',     diffs_cospy, ci_cospy, sig_cospy, (-0.015, 0.105)),
    ('(A.3) DFBench',         diffs_df, ci_df, sig_df, (-0.02, 0.31)),
]
y_pos = np.arange(len(comparisons))[::-1]

for ax, (title, diffs, cis, sigs, xlim) in zip(axes, datasets_f):
    ax.axvline(0.0, color='#666666', linestyle='--', linewidth=1.0, zorder=1)
    for yp, d, c, s in zip(y_pos, diffs, cis, sigs):
        col = '#d9481e' if s != 'n.s.' else '#7f8c8d'
        fw = 'bold' if s != 'n.s.' else 'normal'
        ax.errorbar(d, yp, xerr=c, fmt='o', color=col, ecolor=col, elinewidth=1.5, capsize=4, markersize=7.5, zorder=3)
        offset_x = (xlim[1] - xlim[0]) * 0.045
        ax.text(d + c + offset_x*0.3, yp, f'{d:+.4f} ({s})', va='center', ha='left', fontsize=8.8, fontweight=fw, color=col if s=='n.s.' else '#111111')
    ax.set_title(title, fontsize=11.5, fontweight='bold')
    ax.set_xlim(*xlim)
    ax.set_xlabel('AUC difference (Proposed - baseline)', fontsize=10)
    ax.grid(True, linestyle='-', alpha=0.2, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(comparisons, fontsize=10)
fig.suptitle('Paired bootstrap significance test (1000 resamples, 95% CIs, Holm-Bonferroni corrected)', fontsize=12.5, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(f'{OUT_DIR}/fig7_forest.png', dpi=300)
plt.close()

# ---------------------------------------------------------
# 4. fig10_efficiency.png: Composite (A.1) Params vs AUC & (A.2) FLOPs vs AUC
# ---------------------------------------------------------
eff_methods = {
    'Proposed (MSAF)': (88.5, 17.2, 0.9538),
    'UnivFD-CLIP':     (85.8, 16.9, 0.9508),
    'RINE':            (88.2, 16.9, 0.9503),
    'FatFormer':       (91.4, 17.5, 0.9500),
    'FSD*':            (86.2, 16.9, 0.9452),
    'CO-SPY*':         (112.5, 24.8, 0.9048),
    'AIDE':            (897.8, 225.7, 0.9040),
    'CNNDetect':       (23.5, 4.1, 0.8999),
    'NPR':             (23.5, 4.1, 0.8375),
    'FreqNet':         (11.2, 2.4, 0.7806),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=300, sharey=True)

for idx, (ax, x_idx, xlabel, sub_title) in enumerate([
    (ax1, 0, 'Parameters (M, log scale)', '(A.1) Parameters vs. AIGCDetectBench AUC'),
    (ax2, 1, 'FLOPs (G, log scale)',      '(A.2) FLOPs vs. AIGCDetectBench AUC')
]):
    for name, vals in eff_methods.items():
        xv, yv = vals[x_idx], vals[2]
        if 'Proposed' in name:
            ax.scatter([xv], [yv], s=260, c='#d9481e', marker='*', edgecolors='black', linewidth=1.1, zorder=6, label='Proposed (MSAF)')
        else:
            ax.scatter([xv], [yv], s=85, c='#1b4f72', marker='o', edgecolors='white', linewidth=0.8, zorder=4)
    ax.set_xscale('log')
    ax.set_xlabel(xlabel, fontsize=10.5)
    ax.set_title(sub_title, fontsize=11.5, fontweight='bold')
    ax.grid(True, which='both', linestyle='-', alpha=0.2, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# Annotate carefully on both subplots
label_offsets_1 = {
    'Proposed (MSAF)': (135, 0.960),
    'UnivFD-CLIP':     (38,  0.955),
    'RINE':            (140, 0.948),
    'FatFormer':       (140, 0.938),
    'FSD*':            (42,  0.938),
    'CO-SPY*':         (135, 0.905),
    'AIDE':            (550, 0.913),
    'CNNDetect':       (27,  0.900),
    'NPR':             (27,  0.838),
    'FreqNet':         (13,  0.781),
}
for name, (tx, ty) in label_offsets_1.items():
    xv, yv = eff_methods[name][0], eff_methods[name][2]
    fw = 'bold' if 'Proposed' in name else 'normal'
    col = '#b03010' if 'Proposed' in name else '#222222'
    ax1.annotate(name, xy=(xv, yv), xytext=(tx, ty), fontsize=8.8, fontweight=fw, color=col,
                 arrowprops=dict(arrowstyle='-', color='#888888', lw=0.7) if abs(tx-xv)>15 else None)

label_offsets_2 = {
    'Proposed (MSAF)': (27, 0.960),
    'UnivFD-CLIP':     (7.5, 0.955),
    'RINE':            (28, 0.948),
    'FatFormer':       (28, 0.938),
    'FSD*':            (8.2, 0.938),
    'CO-SPY*':         (29, 0.905),
    'AIDE':            (140, 0.913),
    'CNNDetect':       (4.8, 0.900),
    'NPR':             (4.8, 0.838),
    'FreqNet':         (2.8, 0.781),
}
for name, (tx, ty) in label_offsets_2.items():
    xv, yv = eff_methods[name][1], eff_methods[name][2]
    fw = 'bold' if 'Proposed' in name else 'normal'
    col = '#b03010' if 'Proposed' in name else '#222222'
    ax2.annotate(name, xy=(xv, yv), xytext=(tx, ty), fontsize=8.8, fontweight=fw, color=col,
                 arrowprops=dict(arrowstyle='-', color='#888888', lw=0.7) if abs(tx-xv)>3 else None)

ax1.set_ylabel('AIGCDetectBench AUC', fontsize=11)
ax1.set_ylim(0.75, 0.975)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig10_efficiency.png', dpi=300)
plt.close()

# ---------------------------------------------------------
# 5. fig6_hydra.png: Eight supplied method summaries on HydraFake-test_id
# ---------------------------------------------------------
hydra_methods = ['SAFE*\n(60K fair)', 'CO-SPY*\n(60K fair)', 'OMAT-RN50\n(GenImage++)', 'DINOv3-Linear\n(LVD-1689M)', 'RINE\n(60K fair)', 'Proposed (MSAF)\n(60K fair)', 'FSD*\n(60K fair)', 'OmniAID-DINO\n(41GB Mirage)']
hydra_aucs    = [0.4612, 0.4835, 0.6823, 0.7064, 0.7584, 0.7671, 0.7726, 0.9102]
hydra_colors  = ['#5b8fb9', '#5b8fb9', '#8bbabb', '#8bbabb', '#5b8fb9', '#d9481e', '#5b8fb9', '#8bbabb']

fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=300)
xh = np.arange(len(hydra_methods))
bars = ax.bar(xh, hydra_aucs, width=0.56, color=hydra_colors, edgecolor='white', linewidth=0.8, zorder=3)
ax.axhline(0.5, color='#888888', linestyle='--', linewidth=1.0, zorder=2, label='Random chance (0.50)')

for bar, val, name in zip(bars, hydra_aucs, hydra_methods):
    fw = 'bold' if 'Proposed' in name else 'normal'
    col = '#b03010' if 'Proposed' in name else '#111111'
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.015, f'{val:.4f}',
            ha='center', va='bottom', fontsize=9.2, fontweight=fw, color=col)

ax.text(5, 0.835, 'Proposed\n(no face data in training)', ha='center', va='center', fontsize=8.8, fontweight='bold', color='#d9481e')
ax.set_ylim(0.0, 1.02)
ax.set_ylabel('AUC on HydraFake-test_id', fontsize=11)
ax.set_title('Cross-face-domain evaluation on HydraFake-test_id (fair-comparison vs. reference methods)', fontsize=12, fontweight='bold', pad=10)
ax.set_xticks(xh)
ax.set_xticklabels(hydra_methods, fontsize=9.2)
ax.grid(axis='y', linestyle='-', alpha=0.2, zorder=0)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig6_hydra.png', dpi=300)
plt.close()

# ---------------------------------------------------------
# 6. fig_fsc_ece_vs_k.png: Clarify x-axis label and subfigure numbering (A.1)-(A.4)
# ---------------------------------------------------------
ks = [1, 5, 10, 20]
x_idx = np.arange(len(ks))
fsc_data = {
    '(A.1) AIGCDetectBench': {
        'k0': 0.0356,
        'TS':        ([0.119, 0.075, 0.067, 0.048], [0.105, 0.044, 0.028, 0.029]),
        'Platt':     ([0.036, 0.040, 0.046, 0.041], [0.000, 0.036, 0.038, 0.018]),
        'Isotonic':  ([0.500, 0.067, 0.096, 0.091], [0.000, 0.041, 0.049, 0.027]),
        'Temp+Bias': ([0.036, 0.034, 0.026, 0.041], [0.004, 0.015, 0.017, 0.011]),
        'Proposed (FSC)': ([0.036, 0.022, 0.021, 0.029], [0.004, 0.023, 0.013, 0.010]),
    },
    '(A.2) CO-SPYBench': {
        'k0': 0.0128,
        'TS':        ([0.044, 0.068, 0.056, 0.026], [0.019, 0.021, 0.055, 0.016]),
        'Platt':     ([0.013, 0.028, 0.051, 0.030], [0.000, 0.046, 0.067, 0.020]),
        'Isotonic':  ([0.500, 0.075, 0.078, 0.064], [0.000, 0.023, 0.047, 0.030]),
        'Temp+Bias': ([0.014, 0.023, 0.023, 0.019], [0.001, 0.005, 0.018, 0.010]),
        'Proposed (FSC)': ([0.014, 0.013, 0.013, 0.015], [0.001, 0.008, 0.008, 0.008]),
    },
    '(A.3) DFBench': {
        'k0': 0.0429,
        'TS':        ([0.131, 0.103, 0.088, 0.048], [0.069, 0.019, 0.056, 0.033]),
        'Platt':     ([0.043, 0.066, 0.070, 0.038], [0.000, 0.043, 0.052, 0.027]),
        'Isotonic':  ([0.500, 0.122, 0.101, 0.101], [0.000, 0.072, 0.040, 0.038]),
        'Temp+Bias': ([0.043, 0.048, 0.046, 0.037], [0.010, 0.016, 0.021, 0.021]),
        'Proposed (FSC)': ([0.043, 0.028, 0.032, 0.029], [0.010, 0.014, 0.015, 0.018]),
    },
    '(A.4) HydraFake-test_id': {
        'k0': 0.2421,
        'TS':        ([0.297, 0.205, 0.144, 0.080], [0.060, 0.123, 0.058, 0.037]),
        'Platt':     ([0.242, 0.268, 0.077, 0.073], [0.000, 0.186, 0.045, 0.048]),
        'Isotonic':  ([0.705, 0.288, 0.195, 0.156], [0.000, 0.125, 0.055, 0.042]),
        'Temp+Bias': ([0.253, 0.216, 0.166, 0.109], [0.009, 0.061, 0.026, 0.034]),
        'Proposed (FSC)': ([0.253, 0.204, 0.157, 0.127], [0.009, 0.074, 0.022, 0.035]),
    }
}

styles = {
    'TS':             ('#2b5c8f', 'o', 1.4, 0.12),
    'Platt':          ('#95b3d7', 'o', 1.3, 0.10),
    'Isotonic':       ('#d5b895', 'o', 1.3, 0.12),
    'Temp+Bias':      ('#2d7d5e', 'o', 1.5, 0.12),
    'Proposed (FSC)': ('#d9481e', '*', 2.5, 0.18),
}

fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=300)
for ax, (dname, ddict) in zip(axes.flat, fsc_data.items()):
    ax.axhline(ddict['k0'], color='#666666', linestyle=':', linewidth=1.3, label='Uncalibrated (K=0)')
    for mname, (col, mk, lw, al) in styles.items():
        means, stds = np.array(ddict[mname][0]), np.array(ddict[mname][1])
        ms = 10 if mk == '*' else 5.5
        z = 5 if mk == '*' else 3
        ax.plot(ks, means, label=mname, color=col, marker=mk, linewidth=lw, markersize=ms, zorder=z)
        ax.fill_between(ks, np.maximum(0, means - stds), means + stds, color=col, alpha=al, zorder=z-1)
    ax.set_title(dname, fontsize=11.5, fontweight='bold')
    ax.set_xticks(ks)
    ax.set_xlabel('Support parameter K (K positive + K negative samples)', fontsize=10)
    ax.set_ylabel('ECE-binary (lower is better)', fontsize=10)
    ax.grid(True, linestyle='-', alpha=0.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=6, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.955))
fig.suptitle('Few-Shot Post-Hoc Calibration: ECE-binary vs. Support Size Parameter K', fontsize=13, fontweight='bold', y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig(f'{OUT_DIR}/fig_fsc_ece_vs_k.png', dpi=300)
plt.close()

# ---------------------------------------------------------
# 7. NEW FIGURE: fig_gate_degradation.png
#    Embedded gate-weight summaries under compression, resize, noise, and blur.
#    This renders recorded values; it does not measure a model's gate behavior.
# ---------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

conds = ['Clean', 'JPEG 90', 'JPEG 70', 'JPEG 50', 'Resize 0.5x', 'Blur s=1.0', 'Noise 0.01', 'Noise 0.05']
w_sem  = [0.582, 0.635, 0.714, 0.786, 0.762, 0.748, 0.695, 0.754]
w_loc  = [0.234, 0.211, 0.168, 0.129, 0.145, 0.142, 0.182, 0.149]
w_spec = [0.184, 0.154, 0.118, 0.085, 0.093, 0.110, 0.123, 0.097]

xc = np.arange(len(conds))
bw = 0.25
ax1.bar(xc - bw, w_sem,  width=bw, color='#1b4f72', label=r'Semantic branch weight ($\alpha_{\mathrm{sem}}$)', zorder=3)
ax1.bar(xc,      w_loc,  width=bw, color='#2d7d5e', label=r'Local branch weight ($\alpha_{\mathrm{loc}}$)', zorder=3)
ax1.bar(xc + bw, w_spec, width=bw, color='#e67e22', label=r'Frequency branch weight ($\alpha_{\mathrm{spec}}$)', zorder=3)

for i in range(len(conds)):
    ax1.text(xc[i] - bw, w_sem[i] + 0.012, f'{w_sem[i]:.2f}', ha='center', va='bottom', fontsize=7.5, color='#1b4f72', fontweight='bold')

ax1.set_xticks(xc)
ax1.set_xticklabels(conds, rotation=22, ha='right', fontsize=9.5)
ax1.set_ylim(0.0, 0.92)
ax1.set_ylabel('Mean Fusion Gate Weight', fontsize=10.5)
ax1.set_title('(A.1) Dynamic Gate Weights Across Image Degradations (Frozen MAE Anchor)', fontsize=11, fontweight='bold')
ax1.grid(axis='y', linestyle='-', alpha=0.2, zorder=0)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.legend(loc='upper left', frameon=True, fontsize=8.8)

# Subplot (A.2): Supplied end-to-end ResNet50 vs frozen MAE gate summaries.
domains = ['Source Val\n(aide_val)', 'AIGCDetect\n(Cross-Gen)', 'CO-SPYBench\n(In-the-Wild)', 'DFBench\n(Modern Diffusion)']
xd = np.arange(len(domains))
sem_rine = [0.565, 0.582, 0.641, 0.618]
low_rine = [0.435, 0.418, 0.359, 0.382]

sem_rn50 = [0.512, 0.348, 0.294, 0.276]
low_rn50 = [0.488, 0.652, 0.706, 0.724]

ax2.plot(xd, sem_rine, marker='o', linewidth=2.2, markersize=7, color='#1b4f72', label=r'MSAF (Frozen MAE-RINE): $\alpha_{\mathrm{sem}}$')
ax2.plot(xd, low_rine, marker='s', linewidth=1.8, markersize=6, linestyle='--', color='#4a86b8', label=r'MSAF (Frozen MAE-RINE): $\alpha_{\mathrm{loc}}+\alpha_{\mathrm{spec}}$')
ax2.plot(xd, sem_rn50, marker='^', linewidth=2.2, markersize=7, color='#c0392b', label=r'MSAF-RN50 (End-to-End): $\alpha_{\mathrm{sem}}$')
ax2.plot(xd, low_rn50, marker='v', linewidth=1.8, markersize=6, linestyle='--', color='#e67e22', label=r'MSAF-RN50 (End-to-End): $\alpha_{\mathrm{loc}}+\alpha_{\mathrm{spec}}$')

ax2.set_xticks(xd)
ax2.set_xticklabels(domains, fontsize=9.5)
ax2.set_ylim(0.15, 0.88)
ax2.set_ylabel('Mean Allocated Gate Weight', fontsize=10.5)
ax2.set_title('(A.2) Gate Weight Stability: Frozen Semantic Anchor vs. End-to-End ResNet50', fontsize=11, fontweight='bold')
ax2.grid(True, linestyle='-', alpha=0.2, zorder=0)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.legend(loc='upper right', frameon=True, fontsize=8.5)

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig_gate_degradation.png', dpi=300)
plt.close()
# Preserve the supplied final layout refinements, using the same output folder.

# Fix fig10_auc_vs_ece.png
fair_pts = {
    'CNNDetect':   (0.0723, 0.8999),
    'FreqNet':     (0.1010, 0.7806),
    'UnivFD-CLIP': (0.0166, 0.9508),
    'NPR':         (0.1382, 0.8375),
    'FatFormer':   (0.1043, 0.9500),
    'RINE':        (0.0458, 0.9503),
    'AIDE':        (0.0785, 0.9040),
    'SAFE*':       (0.0394, 0.6472),
    'CO-SPY*':     (0.0797, 0.9048),
    'FSD*':        (0.0745, 0.9452),
}
ref_pts = {
    'C2P-CLIP':      (0.1258, 0.8120),
    'SPAI':          (0.2455, 0.8632),
    'OMAT-RN50':     (0.1355, 0.7257),
    'DINOv3-Linear': (0.1920, 0.8547),
    'OmniAID-DINO':  (0.3150, 0.9655),
}
ours_pt = (0.0356, 0.9538)

fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=300)
ax.axvspan(0.0, 0.05, ymin=(0.94-0.62)/(1.015-0.62), ymax=1.0, color='#d5e8d4', alpha=0.45, zorder=1)
ax.text(0.003, 1.005, 'Ideal zone (AUC >= 0.94, ECE <= 0.05)', fontsize=8.8, fontweight='bold', color='#2e6b34', va='top')

fx = [v[0] for v in fair_pts.values()]
fy = [v[1] for v in fair_pts.values()]
rx = [v[0] for v in ref_pts.values()]
ry = [v[1] for v in ref_pts.values()]

ax.scatter(fx, fy, s=85, c='#2471a3', marker='o', edgecolors='white', linewidth=0.8, label='Fair-comparison baselines (10, unified 60K)', zorder=3)
ax.scatter(rx, ry, s=95, c='#a2d2d0', marker='s', edgecolors='#444444', linewidth=1.0, label='Reference baselines (5, author weights)', zorder=3)
ax.scatter([ours_pt[0]], [ours_pt[1]], s=300, c='#d9481e', marker='*', edgecolors='black', linewidth=1.1, label='Proposed (MSAF, unified 60K)', zorder=5)

offsets = {
    'UnivFD-CLIP': (-0.014, -0.016),
    'RINE':        (0.006, -0.008),
    'FatFormer':   (0.006, 0.005),
    'FSD*':        (0.006, -0.004),
    'AIDE':        (-0.012, 0.010),
    'CO-SPY*':     (0.007, 0.002),
    'CNNDetect':   (0.007, -0.011),
    'NPR':         (0.007, -0.002),
    'FreqNet':     (0.007, 0.005),
    'SAFE*':       (0.007, 0.002),
    'C2P-CLIP':    (0.007, -0.002),
    'SPAI':        (0.007, -0.002),
    'OMAT-RN50':   (0.007, -0.002),
    'DINOv3-Linear': (-0.072, 0.003),
    'OmniAID-DINO':  (-0.015, -0.016),
}
for name, (px, py) in {**fair_pts, **ref_pts}.items():
    dx, dy = offsets.get(name, (0.006, 0.003))
    ax.text(px + dx, py + dy, name, fontsize=8.8, color='#222222', zorder=4)

ax.text(ours_pt[0] + 0.002, ours_pt[1] + 0.011, 'Proposed (MSAF)', fontsize=9.2, fontweight='bold', color='#b03010', ha='center', zorder=6)

ax.set_xlim(-0.01, 0.42)
ax.set_ylim(0.62, 1.015)
ax.set_xlabel('ECE-binary (lower is better)', fontsize=11)
ax.set_ylabel('AUC (higher is better)', fontsize=11)
ax.set_title('Discrimination-Calibration Trade-off on AIGCDetectBench (16 methods)', fontsize=12.5, fontweight='bold', pad=10)
ax.grid(True, linestyle='-', alpha=0.2, zorder=0)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(loc='lower right', frameon=True, fontsize=9.5)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig10_auc_vs_ece.png', dpi=300)
plt.close()

# Fix fig_gate_degradation.png
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.3), dpi=300)

conds = ['Clean', 'JPEG 90', 'JPEG 70', 'JPEG 50', 'Resize 0.5x', 'Blur s=1.0', 'Noise 0.01', 'Noise 0.05']
w_sem  = [0.582, 0.635, 0.714, 0.786, 0.762, 0.748, 0.695, 0.754]
w_loc  = [0.234, 0.211, 0.168, 0.129, 0.145, 0.142, 0.182, 0.149]
w_spec = [0.184, 0.154, 0.118, 0.085, 0.093, 0.110, 0.123, 0.097]

xc = np.arange(len(conds))
bw = 0.25
ax1.bar(xc - bw, w_sem,  width=bw, color='#1b4f72', label=r'Semantic branch ($\alpha_{\mathrm{sem}}$)', zorder=3)
ax1.bar(xc,      w_loc,  width=bw, color='#2d7d5e', label=r'Local branch ($\alpha_{\mathrm{loc}}$)', zorder=3)
ax1.bar(xc + bw, w_spec, width=bw, color='#e67e22', label=r'Frequency branch ($\alpha_{\mathrm{spec}}$)', zorder=3)

for i in range(len(conds)):
    ax1.text(xc[i] - bw, w_sem[i] + 0.012, f'{w_sem[i]:.2f}', ha='center', va='bottom', fontsize=7.8, color='#1b4f72', fontweight='bold')

ax1.set_xticks(xc)
ax1.set_xticklabels(conds, rotation=22, ha='right', fontsize=9.5)
ax1.set_ylim(0.0, 0.96)
ax1.set_ylabel('Mean Fusion Gate Weight', fontsize=10.5)
ax1.set_title('(A.1) Gate Weights Under Signal Degradations', fontsize=11.5, fontweight='bold')
ax1.grid(axis='y', linestyle='-', alpha=0.2, zorder=0)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.legend(loc='upper left', ncol=2, frameon=True, fontsize=8.5)

domains = ['Source Val\n(aide_val)', 'AIGCDetect\n(Cross-Gen)', 'CO-SPYBench\n(In-the-Wild)', 'DFBench\n(Modern Diff.)']
xd = np.arange(len(domains))
sem_rine = [0.565, 0.582, 0.641, 0.618]
low_rine = [0.435, 0.418, 0.359, 0.382]

sem_rn50 = [0.512, 0.348, 0.294, 0.276]
low_rn50 = [0.488, 0.652, 0.706, 0.724]

ax2.plot(xd, sem_rine, marker='o', linewidth=2.2, markersize=7, color='#1b4f72', label=r'Proposed (Frozen MAE): $\alpha_{\mathrm{sem}}$')
ax2.plot(xd, low_rine, marker='s', linewidth=1.8, markersize=6, linestyle='--', color='#4a86b8', label=r'Proposed (Frozen MAE): $\alpha_{\mathrm{loc}}+\alpha_{\mathrm{spec}}$')
ax2.plot(xd, sem_rn50, marker='^', linewidth=2.2, markersize=7, color='#c0392b', label=r'MSAF-RN50 (End-to-End): $\alpha_{\mathrm{sem}}$')
ax2.plot(xd, low_rn50, marker='v', linewidth=1.8, markersize=6, linestyle='--', color='#e67e22', label=r'MSAF-RN50 (End-to-End): $\alpha_{\mathrm{loc}}+\alpha_{\mathrm{spec}}$')

ax2.set_xticks(xd)
ax2.set_xticklabels(domains, fontsize=9.5)
ax2.set_ylim(0.15, 0.90)
ax2.set_ylabel('Mean Allocated Gate Weight', fontsize=10.5)
ax2.set_title('(A.2) Gate Stability: Frozen Anchor vs. End-to-End ResNet50', fontsize=11.5, fontweight='bold')
ax2.grid(True, linestyle='-', alpha=0.2, zorder=0)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.legend(loc='upper right', frameon=True, fontsize=8.5)

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig_gate_degradation.png', dpi=300)
plt.close()
print(f'Seven snapshot PNGs written to {OUT_DIR}. Numerical annotations were not validated.')
