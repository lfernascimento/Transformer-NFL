import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

D = pd.read_pickle('data.pkl')
g = D['g'].copy()
p = pd.read_pickle('pred.pkl')

te = np.where(g.season.values >= 2024)[0]
m = g.margin.values[te].astype(float)
s = g.spread_line.values[te].astype(float)
mu = p['allMu'][te]
sd = p['allSd'][te]
rho = p['allRho'][te]

pred_m = mu[:, 0] - mu[:, 1]
pred_sd = np.sqrt(sd[:, 0]**2 + sd[:, 1]**2 - 2 * rho * sd[:, 0] * sd[:, 1])

erf = np.vectorize(math.erf)
p_tf = 0.5 * (1.0 + erf(pred_m / (pred_sd * math.sqrt(2.0))))
dec = m != 0
y = (m[dec] > 0).astype(float)
p_d = p_tf[dec]

# ---- 1. Backtest metrics ----
ae_tf = np.abs(pred_m - m)
ae_vg = np.abs(s - m)

# Straight-up (ML) accuracy
ml_correct = ((pred_m > 0) == (m > 0))[dec].mean()
# ATS (against closing line) on non-push games
no_push = m != s
ats_correct = ((pred_m > s) == (m > s))[no_push].mean()

print(f"=== TeamNet v2.0 Backtest (2024+, n={len(te)}) ===")
print(f"MAE:        TF={ae_tf.mean():.3f}  Vegas={ae_vg.mean():.3f}  Diff={(ae_tf - ae_vg).mean():+.3f}")
print(f"ML Acc:     {ml_correct:.1%} ({int(((pred_m>0)==(m>0))[dec].sum())}/{dec.sum()})")
print(f"ATS Acc:    {ats_correct:.1%} ({int(((pred_m>s)==(m>s))[no_push].sum())}/{no_push.sum()} non-push)")
print(f"Brier:      {np.mean((np.clip(p_d,1e-7,1-1e-7)-y)**2):.4f}")
print(f"Log-Loss:   {-np.mean(y*np.log(np.clip(p_d,1e-7,1-1e-7))+(1-y)*np.log(1-np.clip(p_d,1e-7,1-1e-7))):.4f}")
print(f"Margin NLL: {np.mean(0.5*np.log(2*np.pi*pred_sd**2)+(m-pred_m)**2/(2*pred_sd**2)):.3f}")

# ---- 2. Plot (2 panels) ----
plt.style.use('seaborn-v0_8-darkgrid')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

# Panel A: Calibration curve
bins = np.linspace(0.05, 0.95, 10)
bin_ids = np.digitize(p_d, bins) - 1
bx, by, bn = [], [], []
for b in range(len(bins) - 1):
    mask = bin_ids == b
    if mask.sum() >= 15:
        bx.append(p_d[mask].mean())
        by.append(y[mask].mean())
        bn.append(mask.sum())

ax1.plot([0, 1], [0, 1], '--', color='gray', linewidth=1.2, label='Perfect calibration')
ax1.plot(bx, by, 'o-', color='#1f77b4', linewidth=2, markersize=6, label='TeamNet v2.0')
for x_pt, y_pt, n_pt in zip(bx, by, bn):
    ax1.annotate(f'n={n_pt}', (x_pt, y_pt), textcoords='offset points', xytext=(0, 8),
                 ha='center', fontsize=7, color='#333333')
ax1.set_title('2024+ Win Probability Calibration', fontsize=11, fontweight='bold')
ax1.set_xlabel('Predicted Home Win Probability')
ax1.set_ylabel('Observed Home Win Rate')
ax1.set_xlim(0.05, 0.95)
ax1.set_ylim(0.05, 0.95)
ax1.legend(loc='upper left', fontsize=9)

# Panel B: Cumulative MAE edge vs Vegas closing line
edge = np.cumsum(ae_vg - ae_tf)
ax2.axhline(0, color='gray', linestyle='--', linewidth=1)
ax2.plot(edge, color='#2ca02c', linewidth=1.8, label='Cumulative |Vegas err| - |TF err|')
ax2.fill_between(range(len(edge)), edge, 0, where=(edge >= 0), color='#2ca02c', alpha=0.15)
ax2.fill_between(range(len(edge)), edge, 0, where=(edge < 0), color='#d62728', alpha=0.15)
ax2.set_title('2024+ Cumulative MAE Edge vs. Vegas (>0 = TF ahead)', fontsize=11, fontweight='bold')
ax2.set_xlabel('Out-of-Sample Game Index (2024+)')
ax2.set_ylabel('Cumulative Points Saved vs. Vegas')
ax2.legend(loc='upper left', fontsize=9)

plt.tight_layout()
plt.savefig('v2_backtest.png', bbox_inches='tight')
print("Saved v2_backtest.png")