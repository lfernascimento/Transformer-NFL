import os, datetime
from common import np,pd,D,P,g,s,y,net,prob,ridge,ridgeSpread
games=pd.read_csv('https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv')
left=P['left']
m,d=net(P['mu'],P['sd'],P['rho'])
r=ridge(D['leftAdj'])
line=games.set_index('game_id').spread_line
today=datetime.date.today().isoformat()
new=pd.DataFrame(dict(logged=datetime.datetime.now().isoformat(timespec='minutes'),game_id=left.game_id,gameday=left.gameday,
    home=left.home_team,away=left.away_team,netMargin=m.round(1),netProb=prob(m,d).round(3),
    ridgeMargin=r.round(1),ridgeProb=prob(r,ridgeSpread).round(3),line=line.reindex(left.game_id).values))
new=new[(new.gameday>today)&games.set_index('game_id').result.reindex(new.game_id).isna().values]
new=new[new.gameday<=(datetime.date.today()+datetime.timedelta(days=7)).isoformat()]
file='predictions.csv'
old=pd.read_csv(file) if os.path.exists(file) else new.iloc[:0]
add=new[~new.game_id.isin(old.game_id)]
log=add if old.empty else pd.concat([old,add])
log.to_csv(file,index=False)
print('added',len(add),'total',len(log))
print(add[['gameday','away','home','netMargin','ridgeMargin','line']].to_string(index=False))
log=log.assign(result=games.set_index('game_id').result.reindex(log.game_id).values).dropna(subset=['result'])
if len(log):
    print('\nscored',len(log),'games, average miss')
    for c in ['netMargin','ridgeMargin','line']: print(f'  {c:12} {(log[c]-log.result).abs().mean():.2f}')
else: print('\nno logged game has a result yet')