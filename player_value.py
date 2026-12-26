import numpy as np, pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

D=pd.read_pickle('data_long.pkl'); g=D['g']; preIds=D['preIds']; preAdj=D['preAdj']
games=pd.read_csv('https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv')
dates=pd.to_datetime(games.set_index('game_id').gameday)
ids=pd.read_csv('players.csv',low_memory=False).dropna(subset=['gsis_id','pfr_id'])
gsis=dict(zip(ids.pfr_id,ids.gsis_id))

rows=[]
for year in range(2016,2026):
    x=pd.read_csv(f'part_{year}.csv',usecols=['nflverse_game_id','play_id','offense_players','defense_players']).rename(columns={'nflverse_game_id':'game_id'})
    p=pd.read_csv(f'{year}.csv.gz',usecols=['game_id','play_id','posteam','home_team','pass','rush','epa'],low_memory=False)
    p=p[((p['pass']==1)|(p.rush==1))&p.epa.notna()&p.posteam.notna()]
    m=p.merge(x,on=['game_id','play_id'])
    m=m[(m.offense_players.fillna('').str.count(';')==10)&(m.defense_players.fillna('').str.count(';')==10)]
    rows.append(m.assign(season=year))
p=pd.concat(rows,ignore_index=True)

off=p.offense_players.str.split(';'); dfn=p.defense_players.str.split(';')
people=sorted(set(off.explode())|set(dfn.explode())); n=len(people); col={x:i for i,x in enumerate(people)}
a=np.array([[col[x] for x in v] for v in off]); b=np.array([[col[x]+n for x in v] for v in dfn])
cols=np.c_[a,b,np.full(len(p),2*n)]
vals=np.ones(cols.shape); vals[:,-1]=(p.posteam==p.home_team)
X=sparse.csr_matrix((vals.ravel(),(np.repeat(np.arange(len(p)),cols.shape[1]),cols.ravel())),shape=(len(p),2*n+1))
epa=p.epa.clip(-4,4).values; season=p.season.values

def values(year,alpha):
    k=season<year
    m=Ridge(alpha,solver='sparse_cg').fit(X[k],epa[k],sample_weight=0.5**((year-1-season[k])/2))
    return m.coef_[:n],m.coef_[n:2*n]

snaps=pd.concat([pd.read_csv(f'snaps_{y}.csv') for y in range(2015,2027)])
snaps['team']=snaps.team.replace({'OAK':'LV','SD':'LAC','STL':'LA'})
snaps['date']=dates.reindex(snaps.game_id).values
snaps['player']=snaps.pfr_player_id.map(gsis)
snaps=snaps.dropna(subset=['player'])

years=range(2018,2027)
rosters={}
for year in years:
    reg=games[(games.season==year)&(games.game_type=='REG')].sort_values('gameday')
    start=pd.Timestamp(reg.gameday.min())
    past=snaps[(snaps.date<start)&(snaps.date>start-pd.Timedelta(days=550))]
    w=0.5**((start-past.date).dt.days/120)
    share={}
    for side in ('offense_pct','defense_pct'):
        x=past[past[side]>0]
        share[side]=(x[side]*w[x.index]).groupby(x.player).sum()/(w[x.index].groupby(x.player).sum()+1)
    for team in D['teams']:
        first=reg[(reg.home_team.replace({'OAK':'LV'})==team)|(reg.away_team.replace({'OAK':'LV'})==team)].game_id.iloc[0]
        who=snaps[(snaps.game_id==first)&(snaps.team==team)].player
        rosters[year,team]=[(x,share['offense_pct'].get(x,0),share['defense_pct'].get(x,0)) for x in who]

def features(alpha):
    f=np.zeros((len(preIds),2))
    season_=g.season.values[preIds]
    for year in years:
        o,d=values(year,alpha)
        team={t:(sum(s*o[col[x]] for x,s,_ in rosters[year,t] if x in col),sum(s*d[col[x]] for x,_,s in rosters[year,t] if x in col)) for t in D['teams']}
        for i in np.where(season_==year)[0]:
            r=g.iloc[preIds[i]]
            f[i]=np.subtract(team[r.home_team],team[r.away_team])
    return f

info=g.iloc[preIds].reset_index(drop=True)
s=info.season.values; y=info.margin.values.astype(float); week=info.week.values
line=info.spread_line.values

def walk(Z,test):
    pred=np.full(len(y),np.nan)
    for year in test:
        tr=(s>=2018)&(s<year)
        scale=Z[tr].std(0)+1e-9
        pred[s==year]=Ridge(30,fit_intercept=False).fit(Z[tr]/scale,y[tr]).predict(Z[s==year]/scale)
    return pred

def score(pred,k):
    k=k&(week>1)
    miss=np.abs(pred-y)[k].mean()
    right=((pred>0)==(y>0))[k&(y!=0)].mean()
    wins=[]
    for year in np.unique(s[k]):
        j=k&(s==year); teams={}
        for h,a,p_,m in zip(info.home_team[j],info.away_team[j],pred[j],y[j]):
            q=1/(1+np.exp(-p_/7.5))
            for t,e,real in ((h,q,(m>0)+0.5*(m==0)),(a,1-q,(m<0)+0.5*(m==0))):
                x=teams.setdefault(t,[0,0]); x[0]+=e; x[1]+=real
        wins+=[abs(e-r) for e,r in teams.values()]
    return miss,right,np.mean(wins)

base=walk(preAdj,range(2021,2027))
choose=(s>=2021)&(s<=2023); late=s>=2024
results={}
for alpha in (300,1000,3000,10000):
    f=features(alpha)
    both=walk(np.c_[preAdj,f],range(2021,2027))
    only=walk(np.c_[preAdj[:,6],f],range(2021,2027))
    results[alpha]=(both,only,f)
    print(f'penalty {alpha:6}  2021-2023 miss {score(both,choose)[0]:.3f}')
best=min(results,key=lambda a:score(results[a][0],choose)[0])
both,only,f=results[best]
rng=np.random.default_rng(0)
def interval(d): return np.percentile([rng.choice(d,len(d)).mean() for _ in range(4000)],[2.5,97.5]).round(3)
print(f'\npenalty chosen on 2021-2023: {best}. games from week 2 on, nothing from the season itself')
for label,k in (('2021-2023',choose),('2024-2026',late),('only 2026',s==2026)):
    print(label)
    for name,pred in (('frozen ridge',base),('ridge + player values',both),('player values only',only)):
        miss,right,wins=score(pred,k)
        print(f'  {name:24} miss {miss:.3f}  winners {right:.1%}  wins per team off by {wins:.2f}')
    j=k&(week>1)
    print(f'  change in miss {(np.abs(both-y)-np.abs(base-y))[j].mean():+.3f} {interval((np.abs(both-y)-np.abs(base-y))[j])}')

o,d=values(2026,best)
names=pd.read_csv('players.csv',low_memory=False).set_index('gsis_id').display_name
pos=pd.read_csv('players.csv',low_memory=False).set_index('gsis_id').position
plays=np.asarray((X[season>=2024]!=0).sum(0)).ravel()
for label,v,shift,sign in (('offense',o,0,False),('defense',d,n,True)):
    t=pd.DataFrame(dict(player=names.reindex(people).values,pos=pos.reindex(people).values,value=v,plays=plays[shift:shift+n]))
    print('\nbest',label,'through 2025');print(t[t.plays>500].sort_values('value',ascending=sign).head(10).round(3).to_string(index=False))