import os, urllib.request
import numpy as np, pandas as pd
from math import erf, sqrt
from sklearn.linear_model import Ridge
base='https://github.com/nflverse/nflverse-data/releases/download/'
for y in range(2014,2027):
    if not os.path.exists(f'{y}.csv.gz'): urllib.request.urlretrieve(f'{base}pbp/play_by_play_{y}.csv.gz',f'{y}.csv.gz')
games=pd.read_csv(base+'schedules/games.csv')
games=games[(games.season>=2014)&games.result.notna()].replace({'OAK':'LV','SD':'LAC','STL':'LA'})
games['date']=pd.to_datetime(games.gameday)
draft=pd.read_csv(base+'draft_picks/draft_picks.csv')
pick=draft.dropna(subset=['gsis_id']).set_index('gsis_id').pick.to_dict()

cols=['game_id','play_id','posteam','epa','pass','rush','down','special','qb_dropback','passer_player_id','rusher_player_id','fumble']
p=pd.concat([pd.read_csv(f'{y}.csv.gz',usecols=cols,low_memory=False) for y in range(2014,2027)])
p=p[p.epa.notna()&p.posteam.notna()].replace({'OAK':'LV','SD':'LAC','STL':'LA'}).sort_values(['game_id','play_id'])
st=p[p.special==1].groupby(['game_id','posteam']).epa.sum().to_dict()
p=p[((p['pass']==1)|(p.rush==1))&p.down.notna()].copy()
p['calm']=np.where(p.fumble==1,0,p.epa)
means={}
for luck,c in ((False,'epa'),(True,'calm')):
    a=p[p['pass']==1].groupby(['game_id','posteam'])[c].mean().to_dict()
    b=p[p.rush==1].groupby(['game_id','posteam'])[c].mean().to_dict()
    means[luck]=(a,b)
db=p[p.qb_dropback==1].copy(); db['qb']=db.passer_player_id.fillna(db.rusher_player_id)
starter=db.groupby(['game_id','posteam']).qb.first().to_dict()
qbGames=db.groupby(['qb','game_id']).epa.agg(['sum','count']).reset_index().merge(games[['game_id','date']],on='game_id')
qbPast={k:v for k,v in qbGames.groupby('qb')}

teams=sorted(set(games[games.season==2025].home_team)); t={x:i for i,x in enumerate(teams)}
rows=[]
for r in games.itertuples():
    for team,opp,h in ((r.home_team,r.away_team,1),(r.away_team,r.home_team,0)):
        k=(r.game_id,team)
        rows.append(dict(date=r.date,off=t[team],de=t[opp],home=h if r.location!='Neutral' else 0,
            st=st.get(k,0)-st.get((r.game_id,opp),0),
            p0=means[False][0].get(k,0),r0=means[False][1].get(k,0),p1=means[True][0].get(k,0),r1=means[True][1].get(k,0)))
tg=pd.DataFrame(rows)

def ratings(date,back,half,luck):
    past=tg[(tg.date<date)&(tg.date>date-pd.Timedelta(days=back))]
    w=0.5**((date-past.date).dt.days.values/half); i=np.arange(len(past))
    X=np.zeros((len(past),65)); X[i,past.off]=1; X[i,32+past.de]=1; X[:,64]=past.home
    out=np.zeros((32,5))
    for k,c in enumerate(['p1','r1'] if luck else ['p0','r0']):
        coef=Ridge(4).fit(X,past[c],sample_weight=w).coef_
        out[:,k]=coef[:32]; out[:,k+2]=coef[32:64]
    S=np.zeros((len(past),32)); S[i,past.off]=1; S[i,past.de]=-1
    out[:,4]=Ridge(8).fit(S,past.st,sample_weight=w).coef_
    return out

def qbRating(qb,date,prior):
    base_=-0.05
    if prior: base_=prior*(0.5-min(np.log(pick.get(qb,260))/np.log(260),1))-0.05
    h=qbPast.get(qb)
    if h is None: return base_
    h=h[h.date<date]
    w=0.5**((date-h.date).dt.days.values/365)
    return (np.sum(w*h['sum'])+base_*150)/(np.sum(w*h['count'])+150)

def build(back=550,half=120,luck=False,prior=0,coach=False):
    out=[]
    for year in range(2017,2027):
        d=games[(games.season==year)&(games.game_type=='REG')]
        date=d.date.min()
        R=ratings(date,back,half,luck)
        first={}; coachNow={}; coachOld={}
        for r in games[games.season==year-1].itertuples():
            coachOld[r.home_team]=r.home_coach; coachOld[r.away_team]=r.away_coach
        for r in d.sort_values('date').itertuples():
            for team,c in ((r.home_team,r.home_coach),(r.away_team,r.away_coach)):
                first.setdefault(team,starter.get((r.game_id,team))); coachNow.setdefault(team,c)
        new={x:float(coachNow.get(x)!=coachOld.get(x)) for x in coachNow}
        q={x:qbRating(first[x],date,prior) for x in first}
        for r in d.itertuples():
            h,a=r.home_team,r.away_team
            f=list(R[t[h]]-R[t[a]])+[q[h]-q[a],0 if r.location=='Neutral' else 1]
            if coach: f.append(new[h]-new[a])
            out.append((year,h,a,r.result,f))
    season=np.array([o[0] for o in out]); margin=np.array([o[3] for o in out],float)
    return season,[o[1] for o in out],[o[2] for o in out],margin,np.array([o[4] for o in out])

def winsMiss(season,h,a,margin,pred,years):
    spread=np.std((pred-margin)[np.isin(season,years)])
    rows=[]
    for k in np.where(np.isin(season,years))[0]:
        q=0.5*(1+erf(pred[k]/spread/sqrt(2))); won=1.0 if margin[k]>0 else 0.0 if margin[k]<0 else 0.5
        rows+=[(season[k],h[k],won,q),(season[k],a[k],1-won,1-q)]
    d=pd.DataFrame(rows,columns=['s','team','won','q']).groupby(['s','team'])[['won','q']].sum()
    return (d.won-d.q).abs().groupby('s').mean()

tune=list(range(2017,2024)); test=[2024,2025,2026]
def evaluate(cfg,alpha):
    season,h,a,margin,X=build(**cfg)
    X=X/(X[np.isin(season,tune)].std(0)+1e-9)
    fit=lambda ids:Ridge(alpha,fit_intercept=False).fit(X[ids],margin[ids])
    pred=np.zeros(len(margin))
    for y in tune: pred[season==y]=fit(np.isin(season,tune)&(season!=y)).predict(X[season==y])
    pred[np.isin(season,test)]=fit(np.isin(season,tune)).predict(X[np.isin(season,test)])
    return winsMiss(season,h,a,margin,pred,tune).mean(),winsMiss(season,h,a,margin,pred,test)

best=dict(back=550,half=120,luck=False,prior=0,coach=False)
def try_(name,change,keep):
    global best
    results=[(evaluate({**best,**c},al)[0],al,c) for c in change for al in [10,30,100,300]]
    score,al,c=min(results,key=lambda r:r[0])
    old=keep[0]
    kept=score<old-0.01
    print(f'{name:22} {score:.3f}  {"kept "+str(c) if kept else "dropped"}')
    if kept: best={**best,**c}; keep[0]=score; keep[1]=al

start=min((evaluate(best,al)[0],al) for al in [10,30,100,300])
keep=[start[0],start[1]]
print(f'{"learned carryover":22} {start[0]:.3f}')
try_('more past seasons',[dict(back=b,half=h) for b in [550,900,1300] for h in [180,270,400]],keep)
try_('rookie QB by draft',[dict(prior=v) for v in [0.1,0.2,0.3]],keep)
try_('fumble luck removed',[dict(luck=True)],keep)
try_('new head coach',[dict(coach=True)],keep)
print('chosen',best,'alpha',keep[1])
for name,cfg in (('before changes',dict(back=550,half=120,luck=False,prior=0,coach=False)),('after changes',best)):
    al=min((evaluate(cfg,a)[0],a) for a in [10,30,100,300])[1]
    s,te=evaluate(cfg,al)
    print(name,'2017-23',round(s,3),' '.join(f'{y} {v:.2f}' for y,v in te.items()),'avg',round(te.mean(),3))