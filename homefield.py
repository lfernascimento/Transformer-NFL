import numpy as np, pandas as pd
from sklearn.linear_model import Ridge

D=pd.read_pickle('data.pkl'); g=D['g']; A=D['adj']
s=g.season.values; y=g.margin.values.astype(float)
tr=(s>=2017)&(s<=2022); te=s>=2024; old=(s>=2017)&(s<=2023)

def fit(X,train,alpha):
    scale=X[train].std(0)+1e-9
    m=Ridge(alpha,fit_intercept=False).fit(X[train]/scale,y[train])
    return m.predict(X/scale),m.coef_/scale

def run(X):
    alpha=min([0.1,1,3,10,30,100,300],key=lambda a:np.abs(fit(X,tr,a)[0]-y)[s==2023].mean())
    pred=fit(X,tr,alpha)[0]
    for year in range(2017,2024):
        pred[s==year]=fit(X,old&(s!=year),alpha)[0][s==year]
    return pred,fit(X,tr,alpha)[1]

pred,coef=run(A)
base=np.abs(pred-y)
print(f'home field in the model: {coef[6]:.1f} points')
for name,k in (('2017-2019',(s>=2017)&(s<=2019)),('2020',s==2020),('2021-2023',(s>=2021)&(s<=2023)),('2024+',te)):
    h=k&(g.location!='Neutral').values
    print(f'  {name}: home teams won by {y[h].mean():.1f} on average')

miss=y-pred; past={}; edge=np.zeros(len(y))
def own(team,season,k=20):
    h=[e for season_,e in past.get(team,[]) if season-season_<=3]
    return sum(h)/(len(h)+k)
for i,r in enumerate(g.itertuples()):
    if r.location!='Neutral':
        edge[i]=own(r.home_team,r.season)
        past.setdefault(r.home_team,[]).append((r.season,miss[i]))
    past.setdefault(r.away_team,[])
    past[r.away_team].append((r.season,miss[i])) if r.location!='Neutral' else None

altitude=((g.home_team=='DEN')&(g.location!='Neutral')).astype(float).values
rng=np.random.default_rng(0)
def interval(d): return np.percentile([rng.choice(d,len(d)).mean() for _ in range(4000)],[2.5,97.5]).round(3)
print('\naverage miss, interval is the change against one home field for everyone')
print(f'{"one for everyone":22} 2017-2023 {base[old].mean():.3f}   2024+ {base[te].mean():.3f}')
for name,x in (('per team',edge),('denver altitude',altitude)):
    p,c=run(np.c_[A,x]); err=np.abs(p-y)
    print(f'{name:22} 2017-2023 {err[old].mean():.3f} {interval((err-base)[old])}   2024+ {err[te].mean():.3f} {interval((err-base)[te])}')
    if name=='denver altitude': print(f'  extra points for denver at home: {c[-1]:.1f}')