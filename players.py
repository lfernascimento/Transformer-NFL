import os, urllib.request
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge

url='https://github.com/nflverse/nflverse-data/releases/download/'
for y in range(2015,2027):
    if not os.path.exists(f'snaps_{y}.csv'): urllib.request.urlretrieve(url+f'snap_counts/snap_counts_{y}.csv',f'snaps_{y}.csv')
snaps=pd.concat([pd.read_csv(f'snaps_{y}.csv') for y in range(2015,2027)])
snaps['team']=snaps.team.replace({'OAK':'LV','SD':'LAC','STL':'LA'})
groupOf={p:k for k,v in {'skill':'WR TE RB FB HB','oline':'T G C OL C/G G/T G/C OT','rush':'DE DT NT DL OLB DT/D','lb':'LB ILB','cover':'CB S FS SS DB'}.items() for p in v.split()}
groups=['skill','oline','rush','lb','cover']
snaps['group']=snaps.position.map(groupOf)
snaps=snaps.dropna(subset=['group','pfr_player_id'])
snaps['share']=np.where(snaps.group.isin(['skill','oline']),snaps.offense_pct,snaps.defense_pct)
snaps=snaps[snaps.share>0]
dates=pd.to_datetime(pd.read_csv(url+'schedules/games.csv').set_index('game_id').gameday)
snaps['date']=dates.reindex(snaps.game_id).values

D=pd.read_pickle('data.pkl'); g=D['g']
teamHist={}; playerHist={}

def typical(player,date):
    h=[(0.5**((date-d).days/120),v) for d,v in playerHist.get(player,[]) if (date-d).days<=550]
    return (sum(w*v for w,v in h)+0.3)/(sum(w for w,v in h)+1)

def missing(team,date,today,power,who_):
    past=[(0.5**((date-d).days/120),who) for d,who in teamHist.get(team,[]) if (date-d).days<=550]
    out=np.zeros(5)
    if not past: return out
    total=sum(w for w,who in past)
    presence={}
    for w,who in past:
        for p,k in who.items(): presence[p]=(presence.get(p,(0,k))[0]+w/total,k)
    for p in set(presence)|set(today):
        before,k=presence.get(p,(0,None))
        value=typical(p,date)
        if (value>=0.5)!=(who_=='starters'): continue
        out[groups.index(today.get(p,k))]+=value**power*((p in today)-before)
    return out

feats={(p,w):{} for p in (1,2) for w in ('starters','backups')}
for date,day in snaps.groupby('date'):
    lineups={(gid,team):dict(zip(x.pfr_player_id,x.group)) for (gid,team),x in day.groupby(['game_id','team'])}
    for (gid,team),today in lineups.items():
        for power,w in feats: feats[power,w][gid,team]=missing(team,date,today,power,w)
    for (gid,team),today in lineups.items(): teamHist.setdefault(team,[]).append((date,today))
    for p,v in zip(day.pfr_player_id,day.share): playerHist.setdefault(p,[]).append((date,v))

s=g.season.values; y=g.margin.values.astype(float); line=g.spread_line.values
tr=(s>=2017)&(s<=2022); va=s==2023; te=s>=2024
def players(power,w='starters'): return np.array([feats[power,w][r.game_id,r.home_team]-feats[power,w][r.game_id,r.away_team] for r in g.itertuples()])

def fit(X,train,alpha):
    scale=X[train].std(0)+1e-9
    return Ridge(alpha,fit_intercept=False).fit(X[train]/scale,y[train]).predict(X/scale)

def run(X):
    alpha=min([0.1,1,3,10,30,100,300],key=lambda a:np.abs(fit(X,tr,a)-y)[va].mean())
    test=fit(X,tr,alpha)
    loso=np.zeros(len(y))
    for year in range(2017,2024):
        k=s==year
        loso[k]=fit(X,(s>=2017)&(s<=2023)&~k,alpha)[k]
    loso[te]=test[te]
    return np.abs(loso-y)

rng=np.random.default_rng(0)
def interval(d): return np.percentile([rng.choice(d,len(d)).mean() for _ in range(4000)],[2.5,97.5]).round(3)

base=run(D['adj'])
old=(s>=2017)&(s<=2023)
def report(name,err):
    print(f'{name:22} 2017-2023 {err[old].mean():.3f} {interval((err-base)[old])}   2024+ {err[te].mean():.3f} {interval((err-base)[te])}')
print('average miss in points, interval is the change against ridge (negative = better)')
report('ridge',base)
for power in (1,2):
    f=players(power)
    print(f'\nvalue = snap share ^ {power}')
    report('all groups',run(np.c_[D['adj'],f]))
    for i,name in enumerate(groups): report('only '+name,run(np.c_[D['adj'],f[:,i]]))
print('\nleak check')
report('only backups',run(np.c_[D['adj'],players(1,'backups')]))
print('\nclosing line  2017-2023',np.abs(line-y)[old].mean().round(3),' 2024+',np.abs(line-y)[te].mean().round(3))
f=players(2); big=np.abs(f).sum(1); big=big>np.quantile(big,0.75)
err=run(np.c_[D['adj'],f])
for name,k in (('games with big lineup changes',big),('other games',~big)):
    k=k&(s>=2017)
    print(f'{name:30} ridge {base[k].mean():.3f}  with players {err[k].mean():.3f}  line {np.abs(line-y)[k].mean():.3f}  games {k.sum()}')