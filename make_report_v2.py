import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

g = pd.read_pickle('data.pkl')['g'].reset_index(drop=True)
for k, file in (('ind', 'pred_v2_ml.pkl'), ('anc', 'pred_v2_ats.pkl')):
    mu = pd.read_pickle(file)['allMu']
    assert len(mu) == len(g), file + ' is from a different data.pkl'
    g[k] = mu[:, 0] - mu[:, 1]

# Travar se os dois arquivos forem identicos (mesmo modelo salvo nos dois)
assert not np.allclose(g['ind'].fillna(0), g['anc'].fillna(0)), \
    'ERRO: pred_v2_ml.pkl e pred_v2_ats.pkl tem exatamente as mesmas previsoes!'

g = g[(g.season >= 2024) & g.margin.notna()]

def stats(d):
    w = d[d.margin != 0]
    s = d[d.margin != d.spread_line]
    out = {}
    for k in ('ind', 'anc', 'spread_line'):
        out[k + '_win'] = ((w[k] > 0) == (w.margin > 0)).sum()
        out[k + '_mae'] = (d[k] - d.margin).abs().mean()
    for k in ('ind', 'anc'):
        hit = ((s[k] > s.spread_line) == (s.margin > s.spread_line)).sum()
        out[k + '_ats'] = (hit, len(s) - hit, len(d) - len(s))
    return out, len(w)

def row(name, d, full):
    o, n = stats(d)
    cells = [str(name)]
    for k in ('ind', 'anc', 'spread_line'):
        x = o[k + '_win']
        cells.append(f'{x/n:.1%}\n{x}/{n}' if full else f'{x}/{n}')
    for k in ('ind', 'anc'):
        a, b, p = o[k + '_ats']
        rec = f'{a}-{b}-{p}' if p else f'{a}-{b}'
        cells.append(f'{a/(a+b):.1%}\n{rec}' if full else rec)
    cells += [f"{o[k + '_mae']:.2f}" for k in ('ind', 'anc', 'spread_line')]
    return cells

seasons = [row(y, d, True) for y, d in g.groupby('season')] + [row('Total', g, True)]
weeks = [row(int(w), d, False) for w, d in g[g.season == 2026].groupby('week')]

head = ['', 'Independent\nwinners', 'Anchored\nwinners', 'Vegas\nwinners',
        'Independent\nATS', 'Anchored\nATS', 'Independent\nMAE', 'Anchored\nMAE', 'Line\nMAE']
x = [0, 2.3, 3.8, 5.2, 6.9, 8.4, 10.1, 11.5, 12.6]

height = 5.2 + len(seasons) * 0.62 + len(weeks) * 0.36
fig = plt.figure(figsize=(13, height), facecolor='#121315')
ax = fig.add_axes([0.035, 0, 0.93, 1])
ax.set_xlim(0, 12.6)
ax.set_ylim(height, 0)
ax.axis('off')

def line(y):
    ax.plot([0, 12.6], [y, y], color='#2c2d30', lw=1)

def text(i, y, s, **kw):
    ax.text(x[i], y, s, ha='left' if i == 0 else 'right', va='center', **kw)

def table(y, title, first, rows, h):
    ax.text(0, y, title, color='#eee', fontsize=19, weight='bold', va='center')
    y += 0.75
    for i, s in enumerate([first] + head[1:]):
        text(i, y, s, color='#eee', fontsize=12.5, weight='bold')
    y += 0.45
    line(y)
    for r in rows:
        bold = 'bold' if r[0] == 'Total' else 'normal'
        for i, s in enumerate(r):
            if '\n' in s:
                top, low = s.split('\n')
                text(i, y + h * 0.36, top, color='#eee', fontsize=13, weight=bold)
                text(i, y + h * 0.69, low, color='#999', fontsize=10.5, weight=bold)
            else:
                text(i, y + h / 2, s, color='#999' if i == 0 and bold != 'bold' else '#eee', fontsize=13, weight=bold)
        y += h
        line(y)
    return y

ax.text(0, 0.5, 'NFL Transformers v2.0 — Model Evaluation (2024–2026)', color='#eee', fontsize=25, weight='bold', va='center')
ax.text(0, 0.98, 'Out-of-sample results  ·  Independent model  ·  Anchored model (takes the closing line as input)', color='#999', fontsize=13, va='center')
y = table(1.55, 'By season', 'Season', seasons, 0.62)
y = table(y + 0.55, '2026 by week', 'Week', weeks, 0.36)
ax.text(0, y + 0.4, 'MAE: average miss on the margin, in points.', color='#999', fontsize=11, va='center')
plt.savefig('nfl_report_v2.png', dpi=130, facecolor=fig.get_facecolor(), bbox_inches='tight')
print('Saved nfl_report_v2.png')