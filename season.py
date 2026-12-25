import sys
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge

sims=int(sys.argv[1]) if len(sys.argv)>1 else 10000
nudge=2.0
D=pd.read_pickle('data.pkl'); P=pd.read_pickle('pred.pkl')
g=D['g']; sched=D['sched']; left=P['left']; teams=D['teams']; t={x:i for i,x in enumerate(teams)}
divs={'AFC East':'BUF MIA NE NYJ','AFC North':'BAL CIN CLE PIT','AFC South':'HOU IND JAX TEN','AFC West':'DEN KC LAC LV',
      'NFC East':'DAL NYG PHI WAS','NFC North':'CHI DET GB MIN','NFC South':'ATL CAR NO TB','NFC West':'ARI LA SEA SF'}
divs={k:v.split() for k,v in divs.items()}
divOf={x:k for k,v in divs.items() for x in v}
conf={x:divOf[x][:3] for x in teams}

s=g.season.values; y=g.margin.values.astype(float)
tr=(s>=2017)&(s<=2022); va=s==2023
scale=D['adj'][tr].std(0)+1e-9
fit=lambda a:Ridge(a,fit_intercept=False).fit(D['adj'][tr]/scale,y[tr])
alpha=min([0.1,1,3,10,30,100,300],key=lambda a:np.abs(fit(a).predict(D['adj'][va]/scale)-y[va]).mean())
model=fit(alpha)
spread=np.std(model.predict(D['adj'][va]/scale)-y[va])
feats=D['pairs'].copy()
atHome=(model.predict(feats.reshape(-1,7)/scale)).reshape(32,32)
feats[...,6]=0
neutral=(model.predict(feats.reshape(-1,7)/scale)).reshape(32,32)

done=sched[sched.result.notna()]
played=[(r.home_team,r.away_team,float(r.result)) for r in done.itertuples()]
rng=np.random.default_rng(0)
mu,sd,rho=P['mu'],P['sd'],P['rho']
mean=mu[:,0]-mu[:,1]
dev=np.sqrt(sd[:,0]**2+sd[:,1]**2-2*rho*sd[:,0]*sd[:,1])
homes=[t[x] for x in left.home_team]; aways=[t[x] for x in left.away_team]

def pct(games,team):
    r=[w for o,w in games[team]]
    return sum(r)/len(r) if r else 0.5

def against(games,team,others):
    r=[w for o,w in games[team] if o in others]
    return sum(r)/len(r) if r else 0.5

def common(games,group):
    shared=set.intersection(*[{o for o,w in games[x]} for x in group])-set(group)
    return shared

def best(games,group,sameDiv,wins):
    if len(group)==1: return group[0]
    shared=common(games,group)
    def head(x):
        others=[o for o in group if o!=x]
        if sameDiv or len(group)==2: return against(games,x,others)
        r={o:[w for p,w in games[x] if p==o] for o in others}
        if all(r[o] and min(r[o])==1 for o in others): return 1
        if all(r[o] and max(r[o])==0 for o in others): return 0
        return 0.5
    divRec=lambda x:against(games,x,divs[divOf[x]])
    confRec=lambda x:against(games,x,[o for o in teams if conf[o]==conf[x]])
    comRec=lambda x:against(games,x,shared) if sameDiv or min(sum(o in shared for o,w in games[y]) for y in group)>=4 else 0.5
    victory=lambda x:np.mean([wins[o] for o,w in games[x] if w==1] or [0])
    schedule=lambda x:np.mean([wins[o] for o,w in games[x]])
    steps=[head,divRec,comRec,confRec,victory,schedule] if sameDiv else [head,confRec,comRec,victory,schedule]
    for step in steps:
        values=[step(x) for x in group]
        keep=[x for x,v in zip(group,values) if v>=max(values)-1e-9]
        if len(keep)<len(group): return best(games,keep,sameDiv,wins)
    return group[rng.integers(len(group))]

def seeds(games,c):
    wins={x:pct(games,x) for x in teams}
    orders={}
    for name,group in divs.items():
        if not name.startswith(c): continue
        rest=list(group); order=[]
        while rest:
            top=max(wins[x] for x in rest)
            pick=best(games,[x for x in rest if wins[x]>=top-1e-9],True,wins)
            order.append(pick); rest.remove(pick)
        orders[name]=order
    winners=[o[0] for o in orders.values()]
    ranked=[]
    while winners:
        top=max(wins[x] for x in winners)
        pick=best(games,[x for x in winners if wins[x]>=top-1e-9],False,wins)
        ranked.append(pick); winners.remove(pick)
    queues=[o[1:] for o in orders.values()]
    for _ in range(3):
        heads=[q[0] for q in queues if q]
        top=max(wins[x] for x in heads)
        pick=best(games,[x for x in heads if wins[x]>=top-1e-9],False,wins)
        ranked.append(pick)
        for q in queues:
            if q and q[0]==pick: q.pop(0)
    return ranked

def playoff(a,b,extra,isNeutral=False):
    m=(neutral if isNeutral else atHome)[t[a],t[b]]+extra[t[a]]-extra[t[b]]
    return a if rng.normal(m,spread)>0 else b

count={x:dict(playoffs=0,division=0,top=0,conference=0,superbowl=0,wins=0) for x in teams}
for sim in range(sims):
    extra=rng.normal(0,nudge,32)
    margins=rng.normal(mean+extra[homes]-extra[aways],dev)
    games={x:[] for x in teams}
    for h,a,m in played+list(zip(left.home_team,left.away_team,margins)):
        w=1.0 if m>0 else 0.0 if m<0 else 0.5
        games[h].append((a,w)); games[a].append((h,1-w))
    for x in teams: count[x]['wins']+=sum(w for o,w in games[x])
    champs=[]
    for c in ['AFC','NFC']:
        order=seeds(games,c)
        for x in order: count[x]['playoffs']+=1
        for x in order[:4]: count[x]['division']+=1
        count[order[0]]['top']+=1
        alive=[order[0]]+[playoff(order[i],order[7-i],extra) for i in (1,2,3)]
        alive.sort(key=order.index)
        alive=[playoff(alive[0],alive[3],extra),playoff(alive[1],alive[2],extra)]
        alive.sort(key=order.index)
        champ=playoff(alive[0],alive[1],extra)
        count[champ]['conference']+=1; champs.append(champ)
    count[playoff(champs[0],champs[1],extra,True)]['superbowl']+=1

table=pd.DataFrame(count).T/sims
table['wins']=table.wins.round(1)
table=table.sort_values(['superbowl','playoffs'],ascending=False)
table.to_csv('season_odds.csv')
show=table.copy()
for c in show.columns[:-1]: show[c]=(show[c]*100).round(1)
print('games played',len(played),'left',len(left),'sims',sims)
print(show.head(16).to_string())
print(show.loc[['SF']].to_string())