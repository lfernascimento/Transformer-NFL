import math
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

# Coordenadas (lat, lon) e fuso aproximado (horas em relação a ET) dos estádios
STADIUM_INFO = {
    'ARI': (33.5276, -112.2626, -2), 'ATL': (33.7554, -84.4008,  0), 'BAL': (39.2780, -76.6227,  0),
    'BUF': (42.7738, -78.7870,  0),  'CAR': (35.2258, -80.8528,  0), 'CHI': (41.8623, -87.6167, -1),
    'CIN': (39.0955, -84.5161,  0),  'CLE': (41.5061, -81.6995,  0), 'DAL': (32.7473, -97.0945, -1),
    'DEN': (39.7439, -105.0201, -2), 'DET': (42.3400, -83.0456,  0), 'GB':  (44.5013, -88.0622, -1),
    'HOU': (29.6847, -95.4107, -1),  'IND': (39.7601, -86.1639,  0), 'JAX': (30.3240, -81.6373,  0),
    'KC':  (39.0489, -94.4839, -1),  'LA':  (33.9535, -118.3390, -3), 'LAC': (33.9535, -118.3390, -3),
    'LV':  (36.0909, -115.1833, -3), 'MIA': (25.9580, -80.2389,  0), 'MIN': (44.9736, -93.2575, -1),
    'NE':  (42.0909, -71.2643,  0),  'NO':  (29.9511, -90.0812, -1), 'NYG': (40.8135, -74.0745,  0),
    'NYJ': (40.8135, -74.0745,  0),  'PHI': (39.9008, -75.1675,  0), 'PIT': (40.4468, -80.0158,  0),
    'SEA': (47.5952, -122.3316, -3), 'SF':  (37.4033, -121.9694, -3), 'TB':  (27.9759, -82.5033,  0),
    'TEN': (36.1665, -86.7713, -1),  'WAS': (38.9076, -76.8645,  0),
}

def haversine_miles(lat1, lon1, lat2, lon2):
    r = 3958.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2)**2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2)**2
    return 2 * r * math.asin(math.sqrt(a))

D = pd.read_pickle('data.pkl')
P = pd.read_pickle('pred.pkl')
g = D['g'].copy().reset_index(drop=True)

# 1) Features de descanso, viagem, fuso e gameday vindos do games.csv (sem leakage)
games_csv = pd.read_csv('https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv')
meta = games_csv.set_index('game_id')[['home_rest', 'away_rest', 'gametime', 'gameday']].reindex(g['game_id'])
g['home_rest'] = meta['home_rest'].fillna(7).values
g['away_rest'] = meta['away_rest'].fillna(7).values
g['gametime'] = meta['gametime'].fillna('13:00').values
g['gameday'] = meta['gameday'].fillna('').values

# Garante ordem cronológica para calcular histórico de jogos apertados
g['orig_idx'] = np.arange(len(g))
g_ord = g.sort_values(['season', 'week', 'gameday', 'game_id']).reset_index(drop=True)

# Histórico dos últimos 8 jogos (<= 7 pts) antes do jogo atual
team_close_hist = {}
close_luck_diff = np.zeros(len(g_ord), dtype=float)

for i, row in g_ord.iterrows():
    h, a = row['home_team'], row['away_team']
    h_hist = team_close_hist.get(h, [])[-8:]
    a_hist = team_close_hist.get(a, [])[-8:]
    h_luck = (sum(h_hist) / len(h_hist) - 0.5) if len(h_hist) >= 3 else 0.0
    a_luck = (sum(a_hist) / len(a_hist) - 0.5) if len(a_hist) >= 3 else 0.0
    close_luck_diff[i] = h_luck - a_luck

    # Atualiza histórico DEPOIS de ler (zero leakage)
    m = row['margin']
    if pd.notna(m) and abs(m) <= 7 and m != 0:
        team_close_hist.setdefault(h, []).append(1.0 if m > 0 else 0.0)
        team_close_hist.setdefault(a, []).append(1.0 if m < 0 else 0.0)

g_ord['close_luck_diff'] = close_luck_diff
g = g_ord.sort_values('orig_idx').reset_index(drop=True)

# Distância de viagem e body clock do visitante
travel_k = np.zeros(len(g), dtype=float)
wc_early = np.zeros(len(g), dtype=float)
for i, row in g.iterrows():
    hi = STADIUM_INFO.get(row['home_team'])
    ai = STADIUM_INFO.get(row['away_team'])
    if hi and ai:
        travel_k[i] = haversine_miles(ai[0], ai[1], hi[0], hi[1]) / 1000.0
        hr = int(str(row['gametime']).split(':')[0]) if ':' in str(row['gametime']) else 13
        if ai[2] <= -3 and hi[2] == 0 and hr <= 13:
            wc_early[i] = 1.0

X_df = pd.DataFrame({
    'rest_diff': np.clip(g['home_rest'] - g['away_rest'], -7, 7) / 7.0,
    'short_wk_diff': ((g['away_rest'] <= 5).astype(float) - (g['home_rest'] <= 5).astype(float)),
    'travel_k': travel_k,
    'wc_early': wc_early,
    'close_luck_diff': g['close_luck_diff'],
})

# Avalia no residual do pred.pkl (treino 2017-2022 -> validação 2023)
valid = g['margin'].notna().values & g['spread_line'].notna().values
season = g['season'].values[valid]
margin = g['margin'].values[valid]
line = g['spread_line'].values[valid]
pred = (P['allMu'][valid, 0] - P['allMu'][valid, 1])
res = margin - pred
X = X_df.values[valid]

tr = (season >= 2017) & (season <= 2022)
va = (season == 2023)
te = (season >= 2024)

print(f'Modelo base: pred.pkl | withAnchor={P.get("withAnchor")} | K={P.get("K")} | decay={P.get("decay")}\n')

def eval_set(name, idx, p_b, p_a):
    ok = (margin[idx] - line[idx]) != 0
    mae_b = np.abs(margin[idx] - p_b).mean()
    mae_a = np.abs(margin[idx] - p_a).mean()
    ats_b = (np.sign(p_b[ok] - line[idx][ok]) == np.sign(margin[idx][ok] - line[idx][ok])).mean()
    ats_a = (np.sign(p_a[ok] - line[idx][ok]) == np.sign(margin[idx][ok] - line[idx][ok])).mean()
    ml_b = (np.sign(p_b) == np.sign(margin[idx])).mean()
    ml_a = (np.sign(p_a) == np.sign(margin[idx])).mean()
    print(f'  {name:10s} ({idx.sum():3d}j) | MAE {mae_b:.4f} -> {mae_a:.4f} ({mae_a-mae_b:+.4f}) | ATS {ats_b:.1%} -> {ats_a:.1%} | ML {ml_b:.1%} -> {ml_a:.1%}')

for name, cols in [
    ('Descanso+Viagem', ['rest_diff', 'short_wk_diff', 'travel_k', 'wc_early']),
    ('Reversao (1 posse)', ['close_luck_diff']),
    ('Tudo junto', list(X_df.columns)),
]:
    cidx = [list(X_df.columns).index(c) for c in cols]
    Xc = X[:, cidx]
    print(f'=== {name} ===')
    for a in [100, 500, 1000]:
        m = Ridge(alpha=a, fit_intercept=False).fit(Xc[tr], res[tr])
        adj = m.predict(Xc)
        coefs = dict(zip(cols, np.round(m.coef_, 3)))
        print(f' [alpha={a}] coefs={coefs}')
        eval_set('Val 2023', va, pred[va], pred[va] + adj[va])
        eval_set('OOS 2024+', te, pred[te], pred[te] + adj[te])
    print()