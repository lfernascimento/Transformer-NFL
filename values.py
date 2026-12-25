import os, urllib.request
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge

url='https://github.com/nflverse/nflverse-data/releases/download/'
def get(name,path):
    if not os.path.exists(name): urllib.request.urlretrieve(url+path,name)
    return name
get('players.csv','players/players.csv')
for y in range(2015,2027): get(f'snaps_{y}.csv',f'snap_counts/snap_counts_{y}.csv')
for y in range(2016,2027): get(f'{y}.csv.gz',f'pbp/play_by_play_{y}.csv.gz')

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
ids=pd.read_csv('players.csv',low_memory=False).dropna(subset=['gsis_id','pfr_id'])
pfr=dict(zip(ids.gsis_id,ids.pfr_id))

rushCols=['sack_player_id','half_sack_1_player_id','half_sack_2_player_id','qb_hit_1_player_id','qb_hit_2_player_id']
cols=['game_id','season','play_type','epa','receiver_player_id','rusher_player_id']+rushCols
p=pd.concat([pd.read_csv(f'{y}.csv.gz',usecols=cols,low_memory=False) for y in range(2016,2027)])
old=p.season<=2022
made=[]
for col,kind in (('receiver_player_id','pass'),('rusher_player_id','run')):
    x=p[(p.play_type==kind)&p[col].notna()&p.epa.notna()]
    made.append(pd.DataFrame(dict(game_id=x.game_id,player=x[col].map(pfr),x=x.epa-p[old&(p.play_type==kind)&p[col].notna()].epa.mean())))
epaGame=pd.concat(made).groupby(['game_id','player']).x.sum().to_dict()
hits=pd.concat([p[['game_id',c]].rename(columns={c:'player'}).assign(x=0.5 if c.startswith('half') else 1) for c in rushCols]).dropna()
hits['player']=hits.player.map(pfr)
hitGame=hits.groupby(['game_id','player']).x.sum().to_dict()

front=snaps[snaps.group.isin(['rush','lb'])&(snaps.share>=0.5)&snaps.season.between(2016,2022)]
frontMean=np.mean([hitGame.get(k,0) for k in zip(front.game_id,front.pfr_player_id)])

D=pd.read_pickle('data.pkl'); g=D['g']
teamHist={}; playerHist={}; epaHist={}; hitHist={}

def recent(hist,player,date,half,k,start):
    h=[(0.5**((date-d).days/half),v) for d,v in hist.get(player,[]) if (date-d).days<=3*half+185]
    return (sum(w*v for w,v in h)+k*start)/(sum(w for w,v in h)+k)

def missing(team,date,today):
    past=[(0.5**((date-d).days/120),who) for d,who in teamHist.get(team,[]) if (date-d).days<=550]
    out=np.zeros(7)
    if not past: return out
    total=sum(w for w,who in past)
    presence={}
    for w,who in past:
        for p,k in who.items(): presence[p]=(presence.get(p,(0,k))[0]+w/total,k)
    for p in set(presence)|set(today):
        before,k=presence.get(p,(0,None))
        group=today.get(p,k)
        share=recent(playerHist,p,date,120,1,0.3)
        if share<0.5: continue
        change=(p in today)-before
        out[groups.index(group)]+=share*change
        if group=='skill': out[5]+=recent(epaHist,p,date,365,8,0)*change
        if group in ('rush','lb'): out[6]+=recent(hitHist,p,date,365,8,0)*change
    return out

feats={}
for date,day in snaps.groupby('date'):
    lineups={(gid,team):dict(zip(x.pfr_player_id,x.group)) for (gid,team),x in day.groupby(['game_id','team'])}
    for (gid,team),today in lineups.items(): feats[gid,team]=missing(team,date,today)
    for (gid,team),today in lineups.items(): teamHist.setdefault(team,[]).append((date,today))
    for gid,player,group,share in zip(day.game_id,day.pfr_player_id,day.group,day.share):
        playerHist.setdefault(player,[]).append((date,share))
        if gid<'2016': continue
        if group=='skill': epaHist.setdefault(player,[]).append((date,epaGame.get((gid,player),0)))
        if group in ('rush','lb'): hitHist.setdefault(player,[]).append((date,hitGame.get((gid,player),0)-frontMean))

f=np.array([feats[r.game_id,r.home_team]-feats[r.game_id,r.away_team] for r in g.itertuples()])
s=g.season.values; y=g.margin.values.astype(float)
tr=(s>=2017)&(s<=2022); va=s==2023; te=s>=2024; old=(s>=2017)&(s<=2023)

def fit(X,train,alpha):
    scale=X[train].std(0)+1e-9
    return Ridge(alpha,fit_intercept=False).fit(X[train]/scale,y[train]).predict(X/scale)

def run(X):
    alpha=min([0.1,1,3,10,30,100,300],key=lambda a:np.abs(fit(X,tr,a)-y)[va].mean())
    pred=fit(X,tr,alpha)
    for year in range(2017,2024):
        pred[s==year]=fit(X,old&(s!=year),alpha)[s==year]
    return np.abs(pred-y)

rng=np.random.default_rng(0)
def interval(d): return np.percentile([rng.choice(d,len(d)).mean() for _ in range(4000)],[2.5,97.5]).round(3)

A=D['adj']
base=run(np.c_[A,f[:,:5]])
def report(name,X):
    err=run(X)
    print(f'{name:28} 2017-2023 {err[old].mean():.3f} {interval((err-base)[old])}   2024+ {err[te].mean():.3f} {interval((err-base)[te])}')
print('average miss, interval is the change against playing time (negative = better)')
report('ridge',A)
report('playing time',np.c_[A,f[:,:5]])
report('+ skill value',np.c_[A,f[:,:6]])
report('+ pass rush value',np.c_[A,f[:,:5],f[:,6]])
report('+ both values',np.c_[A,f])
report('values only, no time',np.c_[A,f[:,5:]])