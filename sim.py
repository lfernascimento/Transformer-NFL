import os
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from league import teams, divs, seeds, pct

sims=10000
if not os.path.exists('data_long.pkl'):
    exec(compile(open('prep.py').read().replace('r.season>=2024','r.season>=2017').replace("'data.pkl'","'data_long.pkl'"),'prep','exec'),{})
D=pd.read_pickle('data_long.pkl'); g=D['g']; t={x:i for i,x in enumerate(teams)}
s=g.season.values; y=g.margin.values.astype(float)

url='https://github.com/nflverse/nflverse-data/releases/download/'
games=pd.read_csv(url+'schedules/games.csv')
dates=pd.to_datetime(games.set_index('game_id').gameday)
snaps=pd.concat([pd.read_csv(f'snaps_{year}.csv') for year in range(2015,2027)])
snaps['team']=snaps.team.replace({'OAK':'LV','SD':'LAC','STL':'LA'})
groupOf={p:k for k,v in {'skill':'WR TE RB FB HB','oline':'T G C OL C/G G/T G/C OT','rush':'DE DT NT DL OLB DT/D','lb':'LB ILB','cover':'CB S FS SS DB'}.items() for p in v.split()}
groups=['skill','oline','rush','lb','cover','qb']
snaps['group']=snaps.position.map(groupOf)
snaps=snaps.dropna(subset=['group','pfr_player_id'])
snaps['share']=np.where(snaps.group.isin(['skill','oline']),snaps.offense_pct,snaps.defense_pct)
snaps=snaps[snaps.share>0]
snaps['date']=dates.reindex(snaps.game_id).values

qbStart={}; qbHist={}
for year in range(2016,2027):
    p=pd.read_csv(f'{year}.csv.gz',usecols=['game_id','posteam','qb_dropback','passer_player_id','rusher_player_id','epa','play_id'],low_memory=False)
    p=p[(p.qb_dropback==1)&p.epa.notna()].sort_values(['game_id','play_id'])
    p['qb']=p.passer_player_id.fillna(p.rusher_player_id)
    qbStart.update(p.groupby(['game_id','posteam']).qb.first().to_dict())
    for (gid,qb),x in p.groupby(['game_id','qb']): qbHist.setdefault(qb,[]).append((dates[gid],x.epa.sum(),len(x)))

def qbRating(qb,date):
    h=[(0.5**((date-d).days/240),e,n) for d,e,n in qbHist.get(qb,[]) if d<date]
    if not h: return -0.05
    return (sum(w*e for w,e,n in h)-0.05*150)/(sum(w*n for w,e,n in h)+150)

teamHist={}; playerHist={}
def share(player,date):
    h=[(0.5**((date-d).days/120),v) for d,v in playerHist.get(player,[]) if (date-d).days<=550]
    return (sum(w*v for w,v in h)+0.3)/(sum(w for w,v in h)+1)

def window(team,date):
    past=[(0.5**((date-d).days/120),who) for d,who in teamHist.get(team,[]) if (date-d).days<=550]
    total=sum(w for w,who in past); presence={}
    for w,who in past:
        for p,k in who.items(): presence[p]=(presence.get(p,(0,k))[0]+w/total,k)
    return presence

lineup={}
for (gid,team),x in snaps.groupby(['game_id','team']): lineup[gid,team]=dict(zip(x.pfr_player_id,x.group))
opener={}
for r in games[games.game_type=='REG'].sort_values('gameday').itertuples():
    for team in (r.home_team,r.away_team):
        team={'OAK':'LV','SD':'LAC','STL':'LA'}.get(team,team)
        opener.setdefault((r.season,team),r.game_id)

feats={}; start={}; now={}
for date,day in snaps.groupby('date'):
    season=int(day.season.iloc[0])
    if season>2015 and season not in start:
        start[season]={}
        for team in teams:
            today=lineup.get((opener.get((season,team)),team),{}); presence=window(team,date); base=np.zeros(5); men={}
            for p in set(presence)|set(today):
                before,k=presence.get(p,(0,None)); group=today.get(p,k); value=share(p,date)
                if value<0.5: continue
                base[groups.index(group)]+=value*((p in today)-before)
                if p in today: men[p]=(groups.index(group),value)
            start[season][team]=(date,base,men)
    for gid,team in set(zip(day.game_id,day.team)):
        presence=window(team,date); today=lineup[gid,team]; out=np.zeros(5)
        for p in set(presence)|set(today):
            before,k=presence.get(p,(0,None)); value=share(p,date)
            if value>=0.5: out[groups.index(today.get(p,k))]+=value*((p in today)-before)
        feats[gid,team]=out
    for gid,team in set(zip(day.game_id,day.team)): teamHist.setdefault(team,[]).append((date,lineup[gid,team]))
    for p,v in zip(day.pfr_player_id,day.share): playerHist.setdefault(p,[]).append((date,v))

zero=np.zeros(5)
f=np.array([feats.get((r.game_id,r.home_team),zero)-feats.get((r.game_id,r.away_team),zero) for r in g.itertuples()])
X=np.c_[D['adj'],f]
tr=(s>=2017)&(s<=2022)
scale=X[tr].std(0)+1e-9
fit=lambda a:Ridge(a,fit_intercept=False).fit(X[tr]/scale,y[tr])
alpha=min([0.1,1,3,10,30,100,300],key=lambda a:np.abs(fit(a).predict(X[s==2023]/scale)-y[s==2023]).mean())
model=fit(alpha)
coef=model.coef_/scale
qbCoef=coef[5]; homeCoef=coef[6]; playerCoef=coef[7:]; rest=coef[:7]

down=np.zeros(6); up=np.zeros(6); healthy=np.zeros(6); hurt=np.zeros(6)
backups=[]; resid={}
preIds=D['preIds']; preAdj=D['preAdj']
for season in range(2017,2024):
    k=np.where(g.season.values[preIds]==season)[0]
    date,_,_=start[season][teams[0]]
    first={team:qbStart.get((opener[season,team],team)) for team in teams}
    sched=g.iloc[preIds[k]]
    for team in teams:
        _,base,men=start[season][team]
        mine=sched[(sched.home_team==team)|(sched.away_team==team)]
        people=list(men.items())+[(None,(5,0))]
        for p,(gr,value) in people:
            path=[]
            for r in mine.itertuples():
                if gr==5:
                    qb=qbStart.get((r.game_id,team)); path.append(qb==first[team])
                    if qb!=first[team]: backups.append(qbRating(qb,date))
                else: path.append(p in lineup.get((r.game_id,team),{}))
            for a,b in zip(path,path[1:]):
                if a: healthy[gr]+=1; down[gr]+=not b
                else: hurt[gr]+=1; up[gr]+=b
    for n,i in zip(k,preIds[k]):
        r=g.iloc[i]; side={}
        for team in (r.home_team,r.away_team):
            _,base,men=start[season][team]
            here=lineup.get((r.game_id,team),{})
            gone=np.zeros(5)
            for p,(gr,value) in men.items():
                if p not in here: gone[gr]-=value
            side[team]=(base+gone,qbRating(qbStart.get((r.game_id,team)),date))
        x=preAdj[n][:7].copy()
        x[5]=side[r.home_team][1]-side[r.away_team][1]
        e=y[i]-x@rest-(side[r.home_team][0]-side[r.away_team][0])@playerCoef
        resid.setdefault((season,r.home_team),[]).append((r.week if 'week' in g else len(resid.get((season,r.home_team),[])),e))
        resid.setdefault((season,r.away_team),[]).append((r.week if 'week' in g else len(resid.get((season,r.away_team),[])),-e))

pDown=down/healthy; pUp=up/hurt; backup=np.mean(backups)
both=[]; when=[]; every=[]
for v in resid.values():
    v=sorted(v); every+=[e for w,e in v]
    for i in range(len(v)):
        for j in range(i+1,len(v)):
            both.append(v[i][1]*v[j][1]); when.append(v[i][0])
slope,level=np.polyfit(when,both,1)
startSd=np.sqrt(max(level,0)); drift=np.sqrt(max(slope,0))
noise=np.sqrt(np.var(every)-2*(startSd**2+drift**2*9))
print('weekly chance of going out',dict(zip(groups,pDown.round(3))))
print('weekly chance of coming back',dict(zip(groups,pUp.round(3))))
print(f'backup qb rating {backup:.3f}  team uncertainty at week 1 {startSd:.1f}  weekly drift {drift:.2f}  game noise {noise:.1f}')

def strength(pairsHome,pairsAway,margin):
    A=np.zeros((len(margin),32))
    A[np.arange(len(margin)),pairsHome]=1; A[np.arange(len(margin)),pairsAway]-=1
    return np.linalg.lstsq(A,margin,rcond=None)[0]

def state(season):
    k=np.where(g.season.values[preIds]==season)[0]
    sched=g.iloc[preIds[k]]
    x=preAdj[k][:,:7].copy(); x[:,5]=0; x[:,6]=0
    power=strength(sched.home_team.map(t).values,sched.away_team.map(t).values,x@rest)
    date=start[season][teams[0]][0]
    qb=np.array([qbRating(qbStart.get((opener[season,team],team)),date) for team in teams])
    base=np.array([start[season][team][1] for team in teams])
    men=[[(gr,value,True) for gr,value in start[season][team][2].values()] for team in teams]
    return power,qb,base,men

def run(power,qb,base,men,left,played,injuries=True,moving=True,playoffs=True,seed=0):
    rng=np.random.default_rng(seed)
    who=[(i,gr,value,ok) for i in range(32) for gr,value,ok in men[i]]+[(i,5,0,True) for i in range(32)]
    team=np.array([w[0] for w in who]); gr=np.array([w[1] for w in who]); value=np.array([w[2] for w in who]); ok0=np.array([w[3] for w in who])
    ok=np.tile(ok0,(sims,1))
    effect=np.zeros((len(who),32))
    for n in range(len(who)):
        effect[n,team[n]]=(qb[team[n]]-backup)*qbCoef if gr[n]==5 else value[n]*playerCoef[gr[n]]
    fixed=power+qb*qbCoef+base@playerCoef
    theta=rng.normal(0,startSd if moving else np.sqrt(startSd**2+drift**2*9),(sims,32))
    def step():
        nonlocal ok,theta
        if injuries:
            u=rng.random(ok.shape)
            ok=np.where(ok,u>=pDown[gr],u<pUp[gr])
        if moving: theta=theta+rng.normal(0,drift,(sims,32))
        return fixed+theta+(ok.astype(float)-ok0)@effect
    margins=[]; homes=[]; aways=[]
    for n,(week,x) in enumerate(left.groupby('week')):
        power_=step() if n else fixed+theta
        h=x.home_team.map(t).values; a=x.away_team.map(t).values
        home=(x.location!='Neutral').values
        margins.append(power_[:,h]-power_[:,a]+homeCoef*home+rng.normal(0,noise,(sims,len(h))))
        homes+=list(x.home_team); aways+=list(x.away_team)
    margins=np.concatenate(margins,1)
    rounds=[step() for _ in range(4)] if playoffs else []
    wins=np.zeros((sims,32)); count={x:np.zeros(3) for x in teams}
    hi=np.array([t[x] for x in homes]); ai=np.array([t[x] for x in aways])
    for i,x in enumerate(teams):
        wins[:,i]=(margins[:,hi==i]>0).sum(1)+(margins[:,ai==i]<0).sum(1)+sum(w for o,w in played.get(x,[]))
    if playoffs:
        def game(sim,r,a,b,home=True):
            m=rounds[r][sim,t[a]]-rounds[r][sim,t[b]]+(homeCoef if home else 0)
            return a if rng.normal(m,noise)>0 else b
        for sim in range(sims):
            table={x:list(played.get(x,[])) for x in teams}
            for h,a,m in zip(homes,aways,margins[sim]):
                w=1.0 if m>0 else 0.0
                table[h].append((a,w)); table[a].append((h,1-w))
            champs=[]
            for c in ['AFC','NFC']:
                order=seeds(table,c)
                for x in order: count[x][0]+=1
                alive=[order[0]]+[game(sim,0,order[i],order[7-i]) for i in (1,2,3)]
                alive.sort(key=order.index)
                alive=[game(sim,1,alive[0],alive[3]),game(sim,1,alive[1],alive[2])]
                alive.sort(key=order.index)
                champ=game(sim,2,alive[0],alive[1]); count[champ][1]+=1; champs.append(champ)
            count[game(sim,3,champs[0],champs[1],False)][2]+=1
    return wins,{x:v/sims for x,v in count.items()}

def results(sched):
    out=np.zeros(32)
    for r in sched[sched.result.notna()].itertuples():
        w=1.0 if r.result>0 else 0.0 if r.result<0 else 0.5
        out[t[r.home_team]]+=w; out[t[r.away_team]]+=1-w
    return out

reg=games[games.game_type=='REG']
print('\nreplay from before week 1, only games already played')
for season in (2024,2025,2026):
    sched=reg[(reg.season==season)&reg.result.notna()]
    actual=results(sched); power,qb,base,men=state(season)
    for name,kw in (('fixed teams',dict(injuries=False,moving=False)),('injuries and movement',{})):
        wins,_=run(power,qb,base,men,sched,{},playoffs=False,**kw)
        low,high=np.percentile(wins,[10,90],0)
        print(f'{season} {name:22} miss {np.abs(wins.mean(0)-actual).mean():.2f}  inside range {((actual>=low)&(actual<=high)).sum()} of 32  SF expected {wins[:,t["SF"]].mean():.1f}, {actual[t["SF"]]:.0f} or more in {(wins[:,t["SF"]]>=actual[t["SF"]]).mean():.1%}')

power,qb,base,men=state(2026)
wins,odds=run(power,qb,base,men,reg[reg.season==2026],{})
pre=pd.DataFrame(odds,index=['playoffs','conference','superbowl']).T
pre['wins']=wins.mean(0)
pre.to_csv('sim_preseason.csv')
print(f'\nfull 2026 from before week 1: SF playoffs {odds["SF"][0]:.0%}  super bowl {odds["SF"][2]:.1%}  13+ wins {(wins[:,t["SF"]]>=13).mean():.1%}  14+ {(wins[:,t["SF"]]>=14).mean():.1%}')


qbNames=pd.read_csv('2026.csv.gz',usecols=['passer_player_id','passer_player_name']).dropna()
qbFix={'ATL':'D.Jones','ARI':'C.Beck','PHI':'T.McKee','PIT':'W.Howard','JAX':'T.Lawrence'}
sched=reg[reg.season==2026]
left=sched[sched.result.isna()]
date=pd.Timestamp(left.gameday.min())
last={}
for r in sched[sched.result.notna()].sort_values('gameday').itertuples():
    for team in (r.home_team,r.away_team): last[team]=r.game_id
thisYear={}
for (gid,team),who in lineup.items():
    if gid.startswith('2026'): thisYear.setdefault(team,{}).update(who)
playing={p for team in teams for p in lineup[last[team],team]}
pairs=D['pairs'][...,:7].copy(); pairs[...,5]=0; pairs[...,6]=0
off=~np.eye(32,dtype=bool)
power=strength(np.where(off)[0],np.where(off)[1],(pairs@rest)[off])
qb=[]; base=[]; men=[]
for team in teams:
    today=lineup[last[team],team]; presence=window(team,date); total=np.zeros(5); mine=[]
    for p in set(presence)|set(today):
        before,k=presence.get(p,(0,None)); group=today.get(p,k); value=share(p,date)
        if value<0.5: continue
        total[groups.index(group)]+=value*((p in today)-before)
        if p in today: mine.append((groups.index(group),value,True))
        elif p in thisYear[team] and p not in playing: mine.append((groups.index(group),value,False))
    starter=qbStart[last[team],team]
    if team in qbFix:
        found=qbNames[qbNames.passer_player_name==qbFix[team]].passer_player_id
        starter=found.iloc[0] if len(found) else qbFix[team]
    qb.append(qbRating(starter,date)); base.append(total); men.append(mine)
done={}
for r in sched[sched.result.notna()].itertuples():
    w=1.0 if r.result>0 else 0.0 if r.result<0 else 0.5
    done.setdefault(r.home_team,[]).append((r.away_team,w)); done.setdefault(r.away_team,[]).append((r.home_team,1-w))
wins,odds=run(power,np.array(qb),np.array(base),men,left,done)
table=pd.DataFrame(odds,index=['playoffs','conference','superbowl']).T
table['wins']=wins.mean(0).round(1)
table=table.sort_values('superbowl',ascending=False)
table.to_csv('sim_now.csv')
show=table.copy()
for c in ['playoffs','conference','superbowl']: show[c]=(show[c]*100).round(1)
print(f'\nfrom today, {len(left)} games left')
print(show.head(10).to_string())