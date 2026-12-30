import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

D = pd.read_pickle('data.pkl')
INJ = pd.read_pickle('injuries_feats.pkl')
g = D['g']

mask = (g.season.values >= 2023) & g.margin.notna().values & g.spread_line.notna().values
season = g.season.values[mask]
margin = g.margin.values[mask]
line = g.spread_line.values[mask]
X = INJ['g'][mask]

def run_walkforward(label, pkl_path, alpha):
    try:
        P = pd.read_pickle(pkl_path)
    except FileNotFoundError:
        print(f'[SKIP] {pkl_path} não encontrado.\n')
        return

    pred = P['allMu'][mask, 0] - P['allMu'][mask, 1]
    res = margin - pred
    print(f'=== {label} ({pkl_path} | withAnchor={P.get("withAnchor")} | alpha={alpha} congelado) ===')

    all_idx = []
    all_pb, all_pa = [], []

    for test_yr in [2025, 2026]:
        tr = season < test_yr
        te = season == test_yr
        m = Ridge(alpha=alpha, fit_intercept=False).fit(X[tr], res[tr])
        pb = pred[te]
        pa = pb + m.predict(X[te])

        ok = (margin[te] - line[te]) != 0
        mae_b = np.abs(margin[te] - pb).mean()
        mae_a = np.abs(margin[te] - pa).mean()
        mae_l = np.abs(margin[te] - line[te]).mean()
        ats_b = (np.sign(pb[ok] - line[te][ok]) == np.sign(margin[te][ok] - line[te][ok])).mean()
        ats_a = (np.sign(pa[ok] - line[te][ok]) == np.sign(margin[te][ok] - line[te][ok])).mean()
        ml_b = (np.sign(pb) == np.sign(margin[te])).mean()
        ml_a = (np.sign(pa) == np.sign(margin[te])).mean()
        print(
            f'  {test_yr} (treino 2023-{test_yr-1}, {te.sum():3d}j) | '
            f'MAE {mae_b:.4f} -> {mae_a:.4f} ({mae_a-mae_b:+.4f}) [lin {mae_l:.4f}] | '
            f'ATS {ats_b:.1%} -> {ats_a:.1%} | ML {ml_b:.1%} -> {ml_a:.1%} | '
            f'coefs={dict(zip(INJ["groups"], np.round(m.coef_, 3)))}'
        )
        all_idx.append(te)
        all_pb.append(pb)
        all_pa.append(pa)

    te_all = np.logical_or.reduce(all_idx)
    pb_all = np.concatenate(all_pb)
    pa_all = np.concatenate(all_pa)
    m_all = margin[te_all]
    l_all = line[te_all]
    ok = (m_all - l_all) != 0

    w_b = (np.sign(pb_all[ok] - l_all[ok]) == np.sign(m_all[ok] - l_all[ok])).sum()
    w_a = (np.sign(pa_all[ok] - l_all[ok]) == np.sign(m_all[ok] - l_all[ok])).sum()
    t = ok.sum()
    print(
        f'  TOTAL 2025-26 ({te_all.sum():3d}j) | '
        f'MAE {np.abs(m_all-pb_all).mean():.4f} -> {np.abs(m_all-pa_all).mean():.4f} [lin {np.abs(m_all-l_all).mean():.4f}] | '
        f'ATS {w_b/t:.1%} ({w_b}-{t-w_b}) -> {w_a/t:.1%} ({w_a}-{t-w_a}) | '
        f'ML {(np.sign(pb_all)==np.sign(m_all)).mean():.1%} -> {(np.sign(pa_all)==np.sign(m_all)).mean():.1%}\n'
    )

run_walkforward('Winners / Independente', 'pred_ml.pkl', alpha=500.0)
run_walkforward('ATS / Ancorado', 'pred_ats.pkl', alpha=1000.0)