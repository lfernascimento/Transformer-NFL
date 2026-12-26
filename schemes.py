import os, urllib.request
import numpy as np, pandas as pd
exec(open('matchups.py').read().split("s=g.season.values")[0])

url='https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/pbp_participation_{}.csv'
rows=[]
for year in range(2016,2026):
    if not os.path.exists(f'part_{year}.csv'): urllib.request.urlretrieve(url.format(year),f'part_{year}.csv')
    x=pd.read_csv(f'part_{year}.csv',low_memory=False).rename(columns={'nflverse_game_id':'game_id'})
    p=pd.read_csv(f'{year}.csv.gz',usecols=['game_id','play_id','posteam','defteam','pass','rush','epa'],low_memory=False)
    p=p[((p['pass']==1)|(p.rush==1))&p.epa.notna()&p.posteam.notna()]
    rows.append(p.merge(x,on=['game_id','play_id']))
p=pd.concat(rows,ignore_index=True); p['date']=dates.reindex(p.game_id).values; p['epa']=p.epa.clip(-4,4)

count=lambda pos:p.offense_personnel.str.extract(rf'(\d) {pos}')[0].astype(float).fillna(0)
p['personnel']=(count('RB').astype(int).astype(str)+count('TE').astype(int).astype(str)).where(p.offense_personnel.notna())
p.loc[p.personnel.notna()&~p.personnel.isin(['11','12','21']),'personnel']='other'
p['formation']=p.offense_formation
p['manzone']=p.defense_man_zone_type.where(p['pass']==1)
p['coverage']=p.defense_coverage_type.where(p['pass']==1)
p['box']=pd.cut(p.defenders_in_box,[0,6,7,20],labels=['light','seven','stacked']).astype(object).where(p.rush==1)
p['rushers']=pd.cut(p.number_of_pass_rushers,[0,3,4,20],labels=['three','four','blitz']).astype(object).where(p['pass']==1)
p.loc[p.defenders_in_box==0,'box']=None
looks={'manzone':'defteam','coverage':'defteam','box':'defteam','rushers':'defteam','personnel':'posteam','formation':'posteam'}
print('share of seasons with data'); print(p.groupby(p.game_id.str[:4])[list(looks)].apply(lambda x:x.notna().mean()).round(2).to_string())

gameDates=np.sort(p.date.unique()); index={d:i for i,d in enumerate(gameDates)}
tid={x:i for i,x in enumerate(sorted(p.posteam.unique()))}
feature={}; steady={}
decay=np.array([[0.5**((d-e)/np.timedelta64(1,'D')/240) if 0<(d-e)/np.timedelta64(1,'D')<=550 else 0 for e in gameDates] for d in gameDates])
for name,chooser in looks.items():
    q=p[p[name].notna()]
    cats=sorted(q[name].unique()); c=q[name].map({v:i for i,v in enumerate(cats)}).values
    other='posteam' if chooser=='defteam' else 'defteam'
    d=q.date.map(index).values
    n=np.zeros((len(gameDates),32,len(cats))); e=n.copy(); used=n.copy()
    np.add.at(n,(d,q[other].map(tid).values,c),1); np.add.at(e,(d,q[other].map(tid).values,c),q.epa.values)
    np.add.at(used,(d,q[chooser].map(tid).values,c),1)
    n,e,used=(np.einsum('ij,jtc->itc',decay,a) for a in (n,e,used))
    league=e.sum(1)/np.maximum(n.sum(1),1)
    mine=(e+60*league[:,None,:])/(n+60)-league[:,None,:]
    mine=mine-(mine*n).sum(2,keepdims=True)/np.maximum(n.sum(2,keepdims=True),1)
    share=used/np.maximum(used.sum(2,keepdims=True),1)
    usual=used.sum(1)/np.maximum(used.sum((1,2)),1)[:,None]
    feature[name]=(mine,share-usual[:,None,:]*(used.sum(2,keepdims=True)>0),other)
    half=q.assign(half=q.date.dt.isocalendar().week.values%2,season=q.game_id.str[:4])
    base=half.groupby(['season','half',name]).epa.mean()
    edge=half.groupby(['season','half',other,name]).epa.mean()-base
    edge=edge-half.groupby(['season','half',other]).epa.mean().sub(half.groupby(['season','half']).epa.mean())
    w=edge.unstack('half').dropna()
    steady[name]=np.corrcoef(w[0],w[1])[0,1]
print('\nis a team edge against a look repeatable? correlation between odd and even weeks')
print({k:round(float(v),2) for k,v in steady.items()})

code=lambda t:tid.get(t,0)
cross=np.zeros((len(g),len(looks)))
for i,r in enumerate(g.itertuples()):
    date=dates[r.game_id].to_datetime64()
    if date not in index: continue
    d=index[date]; h=code(r.home_team); a=code(r.away_team)
    for k,(name,(mine,share,other)) in enumerate(feature.items()):
        cross[i,k]=mine[d,h]@share[d,a]-mine[d,a]@share[d,h]
        if other=='defteam': cross[i,k]=-cross[i,k]

s=g.season.values; y=g.margin.values.astype(float); line=g.spread_line.values
tr=(s>=2017)&(s<=2022); te=(s==2024)|(s==2025); old=(s>=2017)&(s<=2023)
def fit(X,train,alpha):
    scale=X[train].std(0)+1e-9
    return Ridge(alpha,fit_intercept=False).fit(X[train]/scale,y[train]).predict(X/scale)
def run(X):
    alpha=min([0.1,1,3,10,30,100,300,1000],key=lambda a:np.abs(fit(X,tr,a)-y)[s==2023].mean())
    pred=fit(X,tr,alpha)
    for year in range(2017,2024):
        pred[s==year]=fit(X,old&(s!=year),alpha)[s==year]
    return np.abs(pred-y)
rng=np.random.default_rng(0)
def interval(d): return np.percentile([rng.choice(d,len(d)).mean() for _ in range(4000)],[2.5,97.5]).round(3)
start=np.c_[D['adj'],players(1),main]
base=run(start)
def report(label,err):
    print(f'{label:28} 2017-2023 {err[old].mean():.3f} {interval((err-base)[old])}   2024-2025 {err[te].mean():.3f} {interval((err-base)[te])}')
print('\naverage miss, interval is the change against no scheme matchups')
report('no scheme matchups',base)
report('+ all six',run(np.c_[start,cross]))
for k,name in enumerate(looks): report('+ only '+name,run(np.c_[start,cross[:,k]]))
print('closing line 2024-2025',np.abs(line-y)[te].mean().round(3))