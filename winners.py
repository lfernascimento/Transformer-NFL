import numpy as np, pandas as pd
from math import erf, sqrt
from sklearn.linear_model import Ridge, LogisticRegression

D=pd.read_pickle('data.pkl'); g=D['g']
s=g.season.values; margin=g.margin.values.astype(float); line=g.spread_line.values.astype(float)
win=margin>0; ok=margin!=0
tr=(s>=2017)&(s<=2022); va=(s==2023)&ok; te=(s>=2024)&ok
X=D['adj']/(D['adj'][tr].std(0)+1e-9)

def chance(points):
    sd=np.std(points[va]-margin[va])
    return np.array([0.5*(1+erf(p/sd/sqrt(2))) for p in points])

def brier(p,k): return ((p[k]-win[k])**2).mean()
def best(options): return min(options,key=lambda p:brier(p,va))
def ridge(target): return best([chance(Ridge(a,fit_intercept=False).fit(X[tr],target[tr]).predict(X)) for a in [1,3,10,30,100,300]])

models={
    'target margin':ridge(margin),
    'target winner':best([LogisticRegression(C=c,fit_intercept=False,max_iter=1000).fit(X[tr&ok],win[tr&ok]).predict_proba(X)[:,1] for c in [0.003,0.01,0.03,0.1,0.3,1]]),
    'target line':ridge(line),
    'closing line':chance(line),
}

base=models['target margin']>0.5
for name,p in models.items():
    pick=p>0.5
    diff=te&(pick!=base)
    print(f'{name:14} winners {(pick==win)[te].mean():.1%}  brier {brier(p,te):.4f}  different picks {diff.sum()}, right in {(pick==win)[diff].sum()}')