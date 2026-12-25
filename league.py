import numpy as np
teams=['ARI', 'ATL', 'BAL', 'BUF', 'CAR', 'CHI', 'CIN', 'CLE', 'DAL', 'DEN', 'DET', 'GB', 'HOU', 'IND', 'JAX', 'KC', 'LA', 'LAC', 'LV', 'MIA', 'MIN', 'NE', 'NO', 'NYG', 'NYJ', 'PHI', 'PIT', 'SEA', 'SF', 'TB', 'TEN', 'WAS']
rng=np.random.default_rng(1)
divs={'AFC East':'BUF MIA NE NYJ','AFC North':'BAL CIN CLE PIT','AFC South':'HOU IND JAX TEN','AFC West':'DEN KC LAC LV',
      'NFC East':'DAL NYG PHI WAS','NFC North':'CHI DET GB MIN','NFC South':'ATL CAR NO TB','NFC West':'ARI LA SEA SF'}
divs={k:v.split() for k,v in divs.items()}
divOf={x:k for k,v in divs.items() for x in v}
conf={x:divOf[x][:3] for x in teams}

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