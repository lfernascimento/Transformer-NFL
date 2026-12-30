import datetime
import pandas as pd
import requests

# Coordenadas (lat, lon) dos estádios NFL (apenas usados quando roof == 'outdoors')
STADIUM_COORDS = {
    'ARI': (33.5276, -112.2626), 'ATL': (33.7554, -84.4008),  'BAL': (39.2780, -76.6227),
    'BUF': (42.7738, -78.7870),  'CAR': (35.2258, -80.8528),  'CHI': (41.8623, -87.6167),
    'CIN': (39.0955, -84.5161),  'CLE': (41.5061, -81.6995),  'DAL': (32.7473, -97.0945),
    'DEN': (39.7439, -105.0201), 'DET': (42.3400, -83.0456),  'GB':  (44.5013, -88.0622),
    'HOU': (29.6847, -95.4107),  'IND': (39.7601, -86.1639),  'JAX': (30.3240, -81.6373),
    'KC':  (39.0489, -94.4839),  'LA':  (33.9535, -118.3390), 'LAC': (33.9535, -118.3390),
    'LV':  (36.0909, -115.1833), 'MIA': (25.9580, -80.2389),  'MIN': (44.9736, -93.2575),
    'NE':  (42.0909, -71.2643),  'NO':  (29.9511, -90.0812),  'NYG': (40.8135, -74.0745),
    'NYJ': (40.8135, -74.0745),  'PHI': (39.9008, -75.1675),  'PIT': (40.4468, -80.0158),
    'SEA': (47.5952, -122.3316), 'SF':  (37.4033, -121.9694), 'TB':  (27.9759, -82.5033),
    'TEN': (36.1665, -86.7713),  'WAS': (38.9076, -76.8645),
}

games = pd.read_csv('https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv')
today = datetime.date.today().isoformat()
end = (datetime.date.today() + datetime.timedelta(days=7)).isoformat()

upcoming = games[(games.gameday >= today) & (games.gameday <= end) & games.result.isna()].copy()
rows = []

for _, g in upcoming.iterrows():
    roof = str(g.get('roof', '')).lower()
    home = g['home_team']
    if roof != 'outdoors':
        rows.append(dict(game_id=g['game_id'], gameday=g['gameday'], away=g['away_team'], home=home,
                         roof=roof, temp_f=70.0, wind_mph=0.0, precip_mm=0.0, source='indoor_default'))
        continue

    lat, lon = STADIUM_COORDS.get(home, (None, None))
    gametime = str(g.get('gametime', '13:00'))
    hour = int(gametime.split(':')[0]) if ':' in gametime else 13
    day = g['gameday']

    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}"
        f"&hourly=temperature_2m,wind_speed_10m,precipitation"
        f"&temperature_unit=fahrenheit&wind_speed_unit=mph"
        f"&timezone=America%2FNew_York"
        f"&start_date={day}&end_date={day}"
    )
    try:
        data = requests.get(url, timeout=10).json()['hourly']
        temp_f = round(float(data['temperature_2m'][hour]), 1)
        wind_mph = round(float(data['wind_speed_10m'][hour]), 1)
        precip_mm = round(float(data['precipitation'][hour]), 2)
        src = 'open_meteo'
    except Exception as e:
        temp_f, wind_mph, precip_mm, src = 70.0, 0.0, 0.0, f'err:{e}'

    rows.append(dict(game_id=g['game_id'], gameday=g['gameday'], away=g['away_team'], home=home,
                     roof=roof, temp_f=temp_f, wind_mph=wind_mph, precip_mm=precip_mm, source=src))

df = pd.DataFrame(rows)
df.to_csv('weather_forecast.csv', index=False)
print(df[['gameday', 'away', 'home', 'roof', 'temp_f', 'wind_mph', 'precip_mm', 'source']].to_string(index=False))
print(f'\nSalvo weather_forecast.csv ({len(df)} jogos)')