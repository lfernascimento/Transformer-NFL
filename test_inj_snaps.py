import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

GROUPS = {
    'ol':     {'OT', 'OG', 'C', 'T', 'G', 'OL'},
    'skill':  {'WR', 'TE', 'RB', 'FB'},
    'front7': {'DE', 'DT', 'NT', 'DL', 'EDGE', 'LB', 'ILB', 'OLB', 'MLB'},
    'db':     {'CB', 'S', 'SS', 'FS', 'DB'},
}
POS_TO_GRP = {p: g for g, ps in GROUPS.items() for p in ps}
GRP_NAMES = ['ol', 'skill', 'front7', 'db']
STATUS_W = {'Out': 1.0, 'Doubtful': 0.75, 'Questionable': 0.25}

print('Baixando snap_counts e injuries (2023-2026) do nflverse...')
snaps_list, inj_list = [], []
for yr in [2023, 2024, 2025, 2026]:
    try:
        sc = pd.read_csv(f'https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{yr}.csv')
        sc['season'] = yr
        snaps_list.append(sc)
    except Exception as e:
        print(f'  [aviso] snap_counts {yr}: {e}')
    try:
        ij = pd.read_csv(f'https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{yr}.csv.gz')
        ij['season'] = yr
        inj_list.append(ij)
    except Exception as e:
        print(f'  [aviso] injuries {yr}: {e}')

snaps = pd.concat(snaps_list, ignore_index=True)
inj = pd.concat(inj_list, ignore_index=True)

# 1) Normaliza chave do jogador (player name limpo + team + position)
def clean_name(s):
    return (
        s.fillna('')
         .str.lower()
         .str.replace(r'\b(jr|sr|ii|iii|iv|v)\b\.?', '', regex=True)
         .str.replace(r'[^a-z]', '', regex=True)
    )

snaps['pkey'] = clean_name(snaps['player'])
inj['pkey'] = clean_name(inj['full_name'] if 'full_name' in inj.columns else inj['player'])

# Usa o maior % entre ataque e defesa (ignora ST puro para não inflar reserva)
snaps['snap_pct'] = np.maximum(
    snaps.get('offense_pct', 0).fillna(0.0).values,
    snaps.get('defense_pct', 0).fillna(0.0).values,
)

# 2) Calcula média móvel de snap_pct ANTES da semana atual (zero data leakage)
snaps = snaps.sort_values(['season', 'week']).reset_index(drop=True)
player_hist = {}  # (team, pkey) -> list of last 6 snap_pct
snap_lookup = {}  # (season, week, team, pkey) -> pre-game avg snap_pct

for (yr, wk), grp in snaps.groupby(['season', 'week'], sort=True):
    # Primeiro grava o histórico PRÉ-JOGO para esta semana
    for row in grp.itertuples(index=False):
        k = (row.team, row.pkey)
        h = player_hist.get(k, [])
        if h:
            snap_lookup[(yr, wk, row.team, row.pkey)] = float(np.mean(h[-6:]))
    # Depois atualiza o histórico com os snaps jogados nesta semana
    for row in grp.itertuples(index=False):
        k = (row.team, row.pkey)
        player_hist.setdefault(k, []).append(float(row.snap_pct))

# Também guarda o último snap_pct conhecido do jogador antes daquela semana
# (para quem ficou Out na semana anterior e não apareceu em snap_counts na semana atual)
last_known = {}
inj_sorted = inj.sort_values(['season', 'week']).reset_index(drop=True)
snaps_by_yrwk = {(yr, wk): grp for (yr, wk), grp in snaps.groupby(['season', 'week'], sort=True)}

def get_pregame_snap(yr, wk, team, pkey):
    val = snap_lookup.get((yr, wk, team, pkey))
    if val is not None:
        return val
    return last_known.get((team, pkey), 0.15)  # fallback conservador p/ novatos/sem histórico

# Monta matrizes simples e ponderadas por snap_pct para cada (season, week, team)
simple_map = {}
snap_map = {}
processed_weeks = set()

for row in inj_sorted.itertuples(index=False):
    yr, wk = int(row.season), int(row.week)
    if (yr, wk) not in processed_weeks:
        # Atualiza last_known com semanas ANTERIORES a (yr, wk)
        for (sy, sw) in list(snaps_by_yrwk.keys()):
            if (sy < yr) or (sy == yr and sw < wk):
                for sr in snaps_by_yrwk[(sy, sw)].itertuples(index=False):
                    last_known[(sr.team, sr.pkey)] = float(sr.snap_pct)
                del snaps_by_yrwk[(sy, sw)]
        processed_weeks.add((yr, wk))

    pos = getattr(row, 'position', '')
    grp = POS_TO_GRP.get(str(pos).upper())
    if grp is None:
        continue
    status = getattr(row, 'report_status', '')
    w = STATUS_W.get(status, 0.0)
    if w == 0.0:
        continue

    team = row.team
    gidx = GRP_NAMES.index(grp)
    key = (yr, wk, team)
    if key not in simple_map:
        simple_map[key] = np.zeros(4, dtype=np.float32)
        snap_map[key] = np.zeros(4, dtype=np.float32)

    sp = get_pregame_snap(yr, wk, team, row.pkey)
    simple_map[key][gidx] += w
    snap_map[key][gidx] += w * sp

# 3) Alinha com data.pkl e roda walk-forward (2023-2024 -> 2025 | 2023-2025 -> 2026)
D = pd.read_pickle('data.pkl')
g = D['g']
mask = (g.season.values >= 2023) & g.margin.notna().values & g.spread_line.notna().values
season = g.season.values[mask]
week = g.week.values[mask]
home = g.home_team.values[mask]
away = g.away_team.values[mask]
margin = g.margin.values[mask]
line = g.spread_line.values[mask]

n = len(season)
X_simple = np.zeros((n, 4), dtype=np.float32)
X_snap = np.zeros((n, 4), dtype=np.float32)
for i in range(n):
    yr, wk, h, a = int(season[i]), int(week[i]), home[i], away[i]
    X_simple[i] = simple_map.get((yr, wk, a), 0) - simple_map.get((yr, wk, h), 0)
    X_snap[i] = snap_map.get((yr, wk, a), 0) - snap_map.get((yr, wk, h), 0)

print(f'Média |diff| simples: {np.round(np.abs(X_simple).mean(0), 3)}')
print(f'Média |diff| snaps:   {np.round(np.abs(X_snap).mean(0), 3)}\n')

def eval_wf(label, pkl_path, alpha):
    try:
        P = pd.read_pickle(pkl_path)
    except FileNotFoundError:
        print(f'[SKIP] {pkl_path} não encontrado.\n')
        return
    pred = P['allMu'][mask, 0] - P['allMu'][mask, 1]
    res = margin - pred
    print(f'=== {label} ({pkl_path} | alpha={alpha}) ===')

    for mode_name, X in [('Simples (bruto)', X_simple), ('Ponderado (snaps)', X_snap)]:
        all_pb, all_pa, all_m, all_l = [], [], [], []
        for test_yr in [2025, 2026]:
            tr = season < test_yr
            te = season == test_yr
            m = Ridge(alpha=alpha, fit_intercept=False).fit(X[tr], res[tr])
            pb = pred[te]
            pa = pb + m.predict(X[te])
            ok = (margin[te] - line[te]) != 0
            print(
                f'  [{mode_name:17s}] {test_yr} | '
                f'MAE {np.abs(margin[te]-pb).mean():.4f} -> {np.abs(margin[te]-pa).mean():.4f} '
                f'({np.abs(margin[te]-pa).mean()-np.abs(margin[te]-pb).mean():+.4f}) | '
                f'ATS {(np.sign(pa[ok]-line[te][ok])==np.sign(margin[te][ok]-line[te][ok])).mean():.1%} | '
                f'coefs={dict(zip(GRP_NAMES, np.round(m.coef_, 3)))}'
            )
            all_pb.append(pb); all_pa.append(pa); all_m.append(margin[te]); all_l.append(line[te])
        pb_a, pa_a, m_a, l_a = map(np.concatenate, [all_pb, all_pa, all_m, all_l])
        ok = (m_a - l_a) != 0
        w = (np.sign(pa_a[ok] - l_a[ok]) == np.sign(m_a[ok] - l_a[ok])).sum()
        t = ok.sum()
        print(
            f'  --> TOTAL 2025-26 ({mode_name}): '
            f'MAE {np.abs(m_a-pb_a).mean():.4f} -> {np.abs(m_a-pa_a).mean():.4f} '
            f'(lin {np.abs(m_a-l_a).mean():.4f}) | '
            f'ATS {w/t:.1%} ({w}-{t-w}) | '
            f'ML {(np.sign(pa_a)==np.sign(m_a)).mean():.1%}'
        )
    print()

eval_wf('Winners / Independente', 'pred_ml.pkl', alpha=500.0)
eval_wf('ATS / Ancorado', 'pred_ats.pkl', alpha=1000.0)