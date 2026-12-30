import os, urllib.request
import pandas as pd, numpy as np
from sklearn.linear_model import Ridge

cols=['game_id','season','week','game_date','home_team','away_team','home_score','away_score','spread_line','location','posteam','defteam','down','ydstogo','yardline_100','score_differential','game_seconds_remaining','pass','rush','yards_gained','epa','success','sack','interception','fumble_lost','qb_hit','play_id','special','qb_dropback','passer_player_id','rusher_player_id']
for y in range(2016,2027):
    if not os.path.exists(f'{y}.csv.gz'):
        print('downloading',y)
        urllib.request.urlretrieve(f'https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.csv.gz',f'{y}.csv.gz')

p=pd.concat([pd.read_csv(f'{y}.csv.gz',usecols=cols) for y in range(2016,2027)])
g=p.groupby('game_id').first().reset_index().sort_values(['game_date','game_id'])
g=g[['game_id','season','week','game_date','home_team','away_team','home_score','away_score','spread_line','location']].reset_index(drop=True)

allGames=pd.read_csv('https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv')
weather_cols = [c for c in ['game_id','roof','temp','wind'] if c in allGames.columns]
g = g.merge(allGames[weather_cols], on='game_id', how='left')

allp=p.sort_values(['game_date','game_id','play_id'])
p=allp[((allp['pass']==1)|(allp.rush==1))&allp.epa.notna()&allp.down.notna()].copy()
F=np.stack([p.down/4,p.ydstogo.clip(0,30)/10,p.yardline_100/100,p.score_differential.clip(-28,28)/14,p.game_seconds_remaining/3600,p['pass'],p.yards_gained.clip(-15,50)/10,p.epa.clip(-7,7)/1.5,p.success,p.sack,p.interception+p.fumble_lost,p.qb_hit],1).astype('float32')
F=np.nan_to_num(F)
p['row']=np.arange(len(p))
games={k:v for k,v in p.groupby('game_id')}
st=allp[(allp.special==1)&allp.epa.notna()&allp.posteam.notna()]
stNet=st.groupby(['game_id','posteam']).epa.sum().to_dict()

db=p[p.qb_dropback==1].copy()
db['qb']=db.passer_player_id.fillna(db.rusher_player_id)
starter=db.groupby(['game_id','posteam']).qb.first().to_dict()
qbGame={k:(v.epa.sum(),len(v)) for k,v in db.groupby(['game_id','qb'])}

teams=sorted(set(g.home_team))
t={x:i for i,x in enumerate(teams)}
rows=[]
for r in g.itertuples():
    d=games[r.game_id]
    for team,opp,isHome in ((r.home_team,r.away_team,1),(r.away_team,r.home_team,0)):
        o=d[d.posteam==team]
        rows.append(dict(date=r.game_date,off=t[team],de=t[opp],home=isHome if r.location!='Neutral' else 0,
            passEpa=o[o['pass']==1].epa.mean(),rushEpa=o[o.rush==1].epa.mean(),
            st=stNet.get((r.game_id,team),0)-stNet.get((r.game_id,opp),0)))
tg=pd.DataFrame(rows).fillna(0)
tg['date']=pd.to_datetime(tg.date)

def ratings(date):
    past=tg[(tg.date<date)&(tg.date>date-pd.Timedelta(days=550))]
    if len(past)<64: return np.zeros((32,5))
    w=0.5**((date-past.date).dt.days.values/120)
    X=np.zeros((len(past),65))
    i=np.arange(len(past))
    X[i,past.off]=1
    X[i,32+past.de]=1
    X[:,64]=past.home
    out=np.zeros((32,5))
    for k,col in enumerate(['passEpa','rushEpa']):
        c=Ridge(4).fit(X,past[col],sample_weight=w).coef_
        out[:,k]=c[:32]
        out[:,k+2]=c[32:64]
    S=np.zeros((len(past),32))
    S[i,past.off]=1
    S[i,past.de]=-1
    out[:,4]=Ridge(8).fit(S,past.st,sample_weight=w).coef_
    return out

qbHist={}
def qbRating(qb,date):
    h=qbHist.get(qb,[])
    if not h: return -0.05
    w=np.array([0.5**((date-d).days/240) for d,_,_ in h])
    total=sum(wi*e for wi,(_,e,_) in zip(w,h))
    n=sum(wi*c for wi,(_,_,c) in zip(w,h))
    return (total-0.05*150)/(n+150)

def matchup(home,away,date,R,qbHome,qbAway,neutral):
    a=R[t[home]]; b=R[t[away]]
    return np.r_[a-b,qbRating(qbHome,date)-qbRating(qbAway,date),0 if neutral else 1]

hist={}; X=[]; aux=[]; roll=[]; adj=[]; summ={}
qb_home=[]; qb_away=[]; qb_home_r=[]; qb_away_r=[]

def feats(team):
    h=hist.get(team,[])[-8:]
    toks=[]
    for ago,(rowsIds,off) in enumerate(reversed(h)):
        toks+=[(r,o,ago/8) for r,o in zip(rowsIds,off)]
    return toks
def rolling(team):
    h=summ.get(team,[])[-16:]
    if not h: return np.zeros(4)
    a=np.array(h); w=0.88**np.arange(len(a))[::-1]
    return (a*w[:,None]).sum(0)/(w.sum()+2)

regular=set(allGames[allGames.game_type=='REG'].game_id)
preIds=[]; preAdj=[]
def preseason(year,date):
    R=ratings(date)
    games_=g[(g.season==year)&g.game_id.isin(regular)]
    first={}
    for r in games_.itertuples():
        for team in (r.home_team,r.away_team):
            first.setdefault(team,starter.get((r.game_id,team)))
    for i,r in games_.iterrows():
        preIds.append(i)
        preAdj.append(matchup(r.home_team,r.away_team,date,R,first[r.home_team],first[r.away_team],r.location=='Neutral'))

cache={}
for i,r in g.iterrows():
    if r.season>=2024 and r.season!=g.season[i-1]: preseason(r.season,pd.Timestamp(r.game_date))
    d=games[r.game_id]
    date=pd.Timestamp(r.game_date)
    key=(r.season,r.week)
    if key not in cache: cache[key]=ratings(date)
    qh=starter.get((r.game_id,r.home_team)); qa=starter.get((r.game_id,r.away_team))
    qb_home.append(qh); qb_away.append(qa)
    qb_home_r.append(qbRating(qh,date)); qb_away_r.append(qbRating(qa,date))
    adj.append(matchup(r.home_team,r.away_team,date,cache[key],qh,qa,r.location=='Neutral'))
    X.append((feats(r.home_team),feats(r.away_team)))
    roll.append(np.r_[rolling(r.home_team),rolling(r.away_team)])
    cur={}
    for team in (r.home_team,r.away_team):
        o=d[d.posteam==team]; de=d[d.defteam==team]
        cur[team]=[np.nan_to_num(v) for v in (o[o['pass']==1].epa.mean(),o[o.rush==1].epa.mean(),de[de['pass']==1].epa.mean(),de[de.rush==1].epa.mean())]
    aux.append(cur[r.home_team]+cur[r.away_team])
    for team in cur:
        m=d[(d.posteam==team)|(d.defteam==team)]
        hist.setdefault(team,[]).append((m.row.values,(m.posteam==team).values.astype('float32')))
        summ.setdefault(team,[]).append(cur[team])
    for qb in d[d.qb_dropback==1].passer_player_id.dropna().unique():
        e,n=qbGame[(r.game_id,qb)]
        qbHist.setdefault(qb,[]).append((date,e,n))
g['margin']=g.home_score-g.away_score

def qbByName(name):
    names=pd.read_csv('2026.csv.gz',usecols=['passer_player_id','passer_player_name']).dropna()
    found=names[names.passer_player_name==name].passer_player_id
    return found.iloc[0] if len(found) else name

date=pd.Timestamp.today().normalize()
nextAdj=matchup('KC','SF',date,ratings(date),qbByName('P.Mahomes'),qbByName('B.Purdy'),False)
sched=allGames[(allGames.season==2026)&(allGames.game_type=='REG')].reset_index(drop=True)
left=sched[sched.result.isna()].reset_index(drop=True)
qbNow={}
for r in g.itertuples():
    for team in (r.home_team,r.away_team):
        qbNow[team]=starter.get((r.game_id,team))
qbNames=pd.read_csv('2026.csv.gz',usecols=['passer_player_id','passer_player_name']).dropna().drop_duplicates('passer_player_id').set_index('passer_player_id').passer_player_name
qbFix={'ATL':'D.Jones','ARI':'C.Beck','PHI':'T.McKee','PIT':'D.Allar','JAX':'T.Lawrence'}
for team,name in qbFix.items(): qbNow[team]=qbByName(name)
print('starters assumed:',', '.join(f'{x} {qbNames.get(qbNow[x],qbNow[x])}' for x in teams))
today=ratings(date)
leftAdj=np.array([matchup(r.home_team,r.away_team,date,today,qbNow[r.home_team],qbNow[r.away_team],r.location=='Neutral') for r in left.itertuples()])
left_qb_home=[qbNow[r.home_team] for r in left.itertuples()]
left_qb_away=[qbNow[r.away_team] for r in left.itertuples()]
left_qb_home_r=[qbRating(qbNow[r.home_team],date) for r in left.itertuples()]
left_qb_away_r=[qbRating(qbNow[r.away_team],date) for r in left.itertuples()]
pairs=np.array([[matchup(a,b,date,today,qbNow[a],qbNow[b],False) for b in teams] for a in teams])

pd.to_pickle(dict(
    preIds=np.array(preIds),preAdj=np.array(preAdj),sched=sched,left=left,leftAdj=leftAdj,pairs=pairs,teams=teams,g=g,F=F,X=X,
    roll=np.array(roll),aux=np.array(aux,dtype='float32'),next_x=(feats('KC'),feats('SF')),
    next_roll=np.r_[rolling('KC'),rolling('SF')],adj=np.array(adj),next_adj=nextAdj,
    qb_home=qb_home,qb_away=qb_away,qb_home_r=np.array(qb_home_r,dtype='float32'),qb_away_r=np.array(qb_away_r,dtype='float32'),
    left_qb_home=left_qb_home,left_qb_away=left_qb_away,
    left_qb_home_r=np.array(left_qb_home_r,dtype='float32'),left_qb_away_r=np.array(left_qb_away_r,dtype='float32'),
),'data.pkl')
print(len(g),len(F))