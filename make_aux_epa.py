import numpy as np
import pandas as pd

D = pd.read_pickle('data.pkl')
g = D['g']

cols = ['game_id', 'posteam', 'play_type', 'epa', 'wp']
rows = {}

for year in range(2016, 2027):
    p = pd.read_csv(f'{year}.csv.gz', usecols=cols, low_memory=False)
    # Filter to pass/run plays with valid EPA and non-garbage-time win probability (5% to 95%)
    p = p[
        p['play_type'].isin(['pass', 'run'])
        & p['posteam'].notna()
        & p['epa'].notna()
    ]
    if 'wp' in p.columns:
        wp = pd.to_numeric(p['wp'], errors='coerce')
        p = p[(wp >= 0.05) & (wp <= 0.95)]

    agg = p.groupby(['game_id', 'posteam', 'play_type'])['epa'].mean().unstack(fill_value=0.0)
    for (gid, team), vals in agg.iterrows():
        rows[(gid, team)] = (float(vals.get('pass', 0.0)), float(vals.get('run', 0.0)))
    print('processed epa', year, flush=True)

aux = np.zeros((len(g), 2), dtype=np.float32)
for i, r in enumerate(g.itertuples()):
    hp, hr = rows.get((r.game_id, r.home_team), (0.0, 0.0))
    ap, ar = rows.get((r.game_id, r.away_team), (0.0, 0.0))
    aux[i, 0] = hp - ap  # pass EPA diff (home - away)
    aux[i, 1] = hr - ar  # rush EPA diff (home - away)

pd.to_pickle(aux, 'aux_epa.pkl')
print('saved aux_epa.pkl with shape', aux.shape, 'stds:', aux.std(0).round(3))