import os, sys, datetime
from common import np, pd, D, P, g, s, y, net, prob, ridge, ridgeSpread

games = pd.read_csv('https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv')
left = P['left']
m, d = net(P['mu'], P['sd'], P['rho'])
r = ridge(D['leftAdj'])
line_vals = games.set_index('game_id').spread_line.reindex(left.game_id).values

# Tag automática das flags usadas no team.py
tags = []
for k, name in (
    ('withRidge', 'ridge'),
    ('withQB', 'qb'),
    ('withWeather', 'wx'),
    ('withSituational', 'situ'),
    ('withAnchor', 'anc'),
    ('withHuber', 'hub'),
    ('centerRes', 'ctr'),
):
    if P.get(k):
        tags.append(name)
if P.get('injAlpha') is not None:
    tags.append(f"inj{int(P['injAlpha'])}")
flag_str = '+'.join(tags) if tags else 'base'

diff = m - line_vals
pick = np.where(np.abs(diff) >= 0.25, np.where(diff > 0, left.home_team, left.away_team), '-')
is_dog = np.where(
    (np.abs(diff) >= 0.25) & pd.notna(line_vals) & (np.sign(diff) != np.sign(line_vals)),
    'sim', 'nao'
)

today = datetime.date.today().isoformat()
new = pd.DataFrame(dict(
    logged=datetime.datetime.now().isoformat(timespec='minutes'),
    game_id=left.game_id,
    gameday=left.gameday,
    home=left.home_team,
    away=left.away_team,
    netMargin=m.round(2),
    netProb=prob(m, d).round(3),
    ridgeMargin=r.round(1),
    ridgeProb=prob(r, ridgeSpread).round(3),
    line=line_vals,
    diff=np.round(diff, 2),
    pick=pick,
    dog=is_dog,
    flags=flag_str,
))

new = new[(new.gameday > today) & games.set_index('game_id').result.reindex(new.game_id).isna().values]
new = new[new.gameday <= (datetime.date.today() + datetime.timedelta(days=7)).isoformat()]

file = sys.argv[2] if len(sys.argv) > 2 else 'predictions.csv'
old = pd.read_csv(file) if os.path.exists(file) and os.path.getsize(file) > 0 else new.iloc[:0]
add = new[~new.game_id.isin(old.game_id)]
log = add if old.empty else pd.concat([old, add], ignore_index=True)
log.to_csv(file, index=False)

print(f'file={file} | added {len(add)} total {len(log)} (flags: {flag_str})')
if len(add):
    print(add[['gameday', 'away', 'home', 'netMargin', 'line', 'diff', 'pick', 'dog']].to_string(index=False))

scored = log.assign(result=games.set_index('game_id').result.reindex(log.game_id).values).dropna(subset=['result'])
if len(scored):
    print('\nscored', len(scored), 'games, average miss')
    for c in ['netMargin', 'ridgeMargin', 'line']:
        print(f'  {c:12} {(scored[c] - scored.result).abs().mean():.2f}')
    res = scored.result - scored.line
    d_col = scored.netMargin - scored.line
    ok = (res != 0) & d_col.notna()
    if ok.sum():
        w = (np.sign(d_col[ok]) == np.sign(res[ok])).sum()
        print(f'  ATS todos    {w}-{ok.sum()-w} ({w/ok.sum():.1%})')
    hi = ok & (d_col.abs() >= 0.25)
    if hi.sum():
        wh = (np.sign(d_col[hi]) == np.sign(res[hi])).sum()
        print(f'  ATS >=0.25   {wh}-{hi.sum()-wh} ({wh/hi.sum():.1%})')
else:
    print('\nno logged game has a result yet')