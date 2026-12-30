import os, shutil
import pandas as pd

DATA_PATH = 'data.pkl'
BACKUP_PATH = 'data_backup_wx.pkl'
WX_PATH = 'weather_forecast.csv'

if not os.path.exists(WX_PATH):
    raise FileNotFoundError(f'{WX_PATH} não encontrado. Rode primeiro: py fetch_weather.py')

if not os.path.exists(BACKUP_PATH):
    shutil.copy2(DATA_PATH, BACKUP_PATH)
    print(f'Backup criado: {BACKUP_PATH}')

D = pd.read_pickle(DATA_PATH)
wx = pd.read_csv(WX_PATH)
wx_map = wx.set_index('game_id')

left = D['left'].copy()
updated = 0

for col_src, col_dst in [('temp_f', 'temp'), ('wind_mph', 'wind')]:
    if col_dst not in left.columns:
        left[col_dst] = 70.0 if col_dst == 'temp' else 0.0

for idx, row in left.iterrows():
    gid = row['game_id']
    if gid in wx_map.index:
        r = wx_map.loc[gid]
        if str(r.get('source', '')).startswith('err:'):
            continue
        left.at[idx, 'temp'] = float(r['temp_f'])
        left.at[idx, 'wind'] = float(r['wind_mph'])
        updated += 1

D['left'] = left
pd.to_pickle(D, DATA_PATH)

print(f'Atualizados {updated} jogos futuros em data.pkl["left"] com clima do {WX_PATH}.')
print(left[left['game_id'].isin(wx_map.index)][['game_id', 'away_team', 'home_team', 'temp', 'wind']].to_string(index=False))