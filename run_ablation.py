import os, shutil, subprocess
import numpy as np
import pandas as pd

# Faz backup de pred.pkl para restaurar no final
has_pred = os.path.exists('pred.pkl')
if has_pred:
    shutil.copy2('pred.pkl', 'pred_backup_ablation.pkl')

D = pd.read_pickle('data.pkl')
g = D['g']
mask_23 = (g.season.values == 2023) & g.margin.notna().values & g.spread_line.notna().values
mask_24 = (g.season.values >= 2024) & g.margin.notna().values & g.spread_line.notna().values

configs = [
    ('FULL (pacote atual)', ['--with-ridge', '--with-qb', '--with-weather', '--situational', '--k=16', '--decay=0.10']),
    ('- qb',                ['--with-ridge', '--with-weather', '--situational', '--k=16', '--decay=0.10']),
    ('- weather',           ['--with-ridge', '--with-qb', '--situational', '--k=16', '--decay=0.10']),
    ('- situational',       ['--with-ridge', '--with-qb', '--with-weather', '--k=16', '--decay=0.10']),
    ('- decay (decay=0)',   ['--with-ridge', '--with-qb', '--with-weather', '--situational', '--k=16', '--decay=0.0']),
    ('SOLO ridge',          ['--with-ridge']),
]

def eval_mask(P, m):
    pred = P['allMu'][m, 0] - P['allMu'][m, 1]
    y = g.margin.values[m]
    line = g.spread_line.values[m]
    mae = np.abs(y - pred).mean()
    ml = (np.sign(pred) == np.sign(y)).mean() * 100
    ok = (y - line) != 0
    ats = (np.sign(pred[ok] - line[ok]) == np.sign(y[ok] - line[ok])).mean() * 100
    return mae, ml, ats

rows = []
print('=== ABLAÇÃO DE FLAGS (Independente / sem --anchor) ===')
print(f'{"Config":22s} | {"MAE 23":>6} | {"MAE 24+":>7} | {"ML 24+":>6} | {"ATS 24+":>7}')
print('-' * 60)

try:
    for name, flags in configs:
        subprocess.run(['py', 'team.py'] + flags, check=True, stdout=subprocess.DEVNULL)
        P = pd.read_pickle('pred.pkl')
        m23, _, _ = eval_mask(P, mask_23)
        m24, ml24, ats24 = eval_mask(P, mask_24)
        print(f'{name:22s} | {m23:6.3f} | {m24:7.3f} | {ml24:5.1f}% | {ats24:6.1f}%')
        rows.append((name, m23, m24, ml24, ats24))
finally:
    if has_pred and os.path.exists('pred_backup_ablation.pkl'):
        shutil.move('pred_backup_ablation.pkl', 'pred.pkl')
        print('\npred.pkl original restaurado.')