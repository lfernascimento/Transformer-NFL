import numpy as np, pandas as pd
exec(open('players.py').read().split("def fit(")[0])

kinds=['pass','run','pressure','explosive']
rows=[]
for year in range(2016,2027):
    p=pd.read_csv(f'{year}.csv.gz',usecols=['game_id','posteam','defteam','pass','rush','epa','sack','qb_hit','yards_gained','qb_dropback'],low_memory=False)
    p=p[((p['pass']==1)|(p.rush==1))&p.epa.notna()&p.posteam.notna()].copy()
    p['passEpa']=p.epa.where(p['pass']==1)
    p['runEpa']=p.epa.where(p.rush==1)
    p['pressure']=((p.sack==1)|(p.qb_hit==1)).astype(float).where(p.qb_dropback==1)
    p['explosive']=(((p['pass']==1)&(p.yards_gained>=20))|((p.rush==1)&(p.yards_gained>=10))).astype(float)
    rows.append(p.groupby(['game_id','posteam','defteam'])[['passEpa','runEpa','pressure','explosive']].mean().reset_index())
units=pd.concat(rows); units['date']=dates.reindex(units.game_id).values
cols=['passEpa','runEpa','pressure','explosive']

def rating(h,date,league):
    h=[(0.5**((date-d).days/120),v) for d,v in h if 0<(date-d).days<=550]
    return (sum((w*v for w,v in h),np.zeros(4))+4*league)/(sum(w for w,v in h)+4)-league

offHist={}; defHist={}; pre={}
for date,day in units.sort_values('date').groupby('date'):
    past=units[(units.date<date)&(units.date>date-pd.Timedelta(days=550))]
    league=past[cols].mean().values if len(past) else day[cols].mean().values
    for r in day.itertuples():
        pre[r.game_id,r.posteam]=(rating(offHist.get(r.posteam,[]),date,league),rating(defHist.get(r.posteam,[]),date,league))
    for r in day.itertuples():
        v=np.array([r.passEpa,r.runEpa,r.pressure,r.explosive])
        offHist.setdefault(r.posteam,[]).append((date,v)); defHist.setdefault(r.defteam,[]).append((date,v))

main=[]; cross=[]; people=[]
for r in g.itertuples():
    ho,hd=pre[r.game_id,r.home_team]; ao,ad=pre[r.game_id,r.away_team]
    main.append(np.r_[ho-ao,hd-ad])
    cross.append(ho*ad-ao*hd)
    hm=feats[1,'starters'][r.game_id,r.home_team]; am=feats[1,'starters'][r.game_id,r.away_team]
    side=lambda miss,off,opp: np.array([miss[1]*opp[1][2], miss[0]*opp[1][0], miss[4]*opp[0][0], miss[2]*opp[0][2], miss[3]*opp[0][1]])
    people.append(side(hm,ho,(ao,ad))-side(am,ao,(ho,hd)))
main=np.array(main); cross=np.array(cross); people=np.array(people)

s=g.season.values; y=g.margin.values.astype(float); line=g.spread_line.values
tr=(s>=2017)&(s<=2022); te=s>=2024; old=(s>=2017)&(s<=2023)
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
players1=players(1)
start=np.c_[D['adj'],players1,main]
base=run(start)
def report(name,err):
    print(f'{name:34} 2017-2023 {err[old].mean():.3f} {interval((err-base)[old])}   2024+ {err[te].mean():.3f} {interval((err-base)[te])}')
print('average miss, interval is the change against no matchups (negative = better)')
report('no matchups',base)
report('+ unit against unit',run(np.c_[start,cross]))
report('+ missing players against opponent',run(np.c_[start,people]))
report('+ both',run(np.c_[start,cross,people]))

from sklearn.ensemble import HistGradientBoostingRegressor
X=np.c_[start,cross,people]
def boost(train): return HistGradientBoostingRegressor(loss='absolute_error',max_depth=2,learning_rate=0.02,max_iter=200,min_samples_leaf=50).fit(X[train],y[train]).predict(X)
pred=boost(tr)
for year in range(2017,2024): pred[s==year]=boost(old&(s!=year))[s==year]
report('boosted trees, finds its own mixes',np.abs(pred-y))
print('\nclosing line  2017-2023',np.abs(line-y)[old].mean().round(3),' 2024+',np.abs(line-y)[te].mean().round(3))