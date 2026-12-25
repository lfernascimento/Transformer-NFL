import sys, math
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.linear_model import Ridge
from pretrain import PlayEncoder, load

quick='--quick' in sys.argv
useRidge=True
device='cuda' if torch.cuda.is_available() else 'cpu'
K=16
D=pd.read_pickle('data.pkl'); g=D['g']
n=len(g); season=g.season.values

def playStates():
    enc=PlayEncoder().to(device)
    enc.load_state_dict(torch.load('play_encoder.pt',map_location=device))
    enc.eval()
    index={gid:i for i,gid in enumerate(g.game_id)}
    plays=torch.zeros(n*2,224,137,dtype=torch.half)
    mask=torch.zeros(n*2,224,dtype=torch.bool)
    for year in range(2016,2027):
        p=pd.read_csv(f'{year}.csv.gz',usecols=['game_id','play_id','play_type','posteam','home_team'],low_memory=False)
        p=p[p.play_type.isin(['pass','run','punt','field_goal','kickoff','extra_point'])&p.posteam.notna()].sort_values(['game_id','play_id'])
        games={k:v for k,v in p.groupby('game_id')}
        for gid,(x,_,size) in zip(sorted(games),load(year)):
            if gid not in index: continue
            i=index[gid]
            with torch.no_grad(): z=enc(torch.from_numpy(x)[None].to(device))[0][0].cpu()
            d=games[gid].iloc[:size-1]
            both=torch.cat([z[1:size],torch.from_numpy(x[1:size,7:])],1).half()
            for side,team in enumerate((g.home_team[i],g.away_team[i])):
                plays[2*i+side,:size-1]=both
                mask[2*i+side,:size-1]=torch.from_numpy(d.posteam.values==team)
        print('encoded',year,flush=True)
    valid=plays.abs().sum(2)>0
    return plays,mask,valid&~mask

class Pooler(nn.Module):
    def __init__(self):
        super().__init__()
        self.score=nn.Sequential(nn.Linear(137,64),nn.Tanh(),nn.Linear(64,4))
        self.value=nn.Linear(137,32)
        self.head=nn.Sequential(nn.Dropout(0.2),nn.Linear(256,8))
    def side(self,x,mask):
        w=self.score(x).masked_fill(~mask[...,None],-1e9).softmax(1)
        return (w.transpose(1,2)@self.value(x)).flatten(1)
    def forward(self,x,off,de):
        vec=torch.cat([self.side(x,off),self.side(x,de)],1)
        return vec,self.head(vec)

def gameVectors():
    plays,off,de=playStates()
    now=torch.from_numpy(D['aux']).reshape(n*2,4).float()
    later=torch.zeros(n*2,4); has=torch.zeros(n*2,dtype=torch.bool); last={}
    seasons=np.repeat(season,2)
    for i,r in enumerate(g.itertuples()):
        for side,team in enumerate((r.home_team,r.away_team)):
            j=2*i+side
            if team in last:
                k=last[team]
                if (seasons[k]<=2022)==(seasons[j]<=2022): later[k]=now[j]; has[k]=True
            last[team]=j
    trainIds=torch.from_numpy(np.where(seasons<=2022)[0]); valIds=torch.from_numpy(np.where(seasons==2023)[0])
    scale=now[trainIds].std(0)
    target=torch.cat([now,later],1)/scale.repeat(2)
    def errors(net,ids):
        _,out=net(plays[ids].float().to(device),off[ids].to(device),de[ids].to(device))
        e=(out-target[ids].to(device))**2
        nxt=has[ids].to(device)
        return e[:,:4].mean(),e[nxt,4:].mean() if nxt.any() else e.sum()*0
    torch.manual_seed(0)
    net=Pooler().to(device)
    opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=0.05)
    best=1e9; bad=0
    for epoch in range(3 if quick else 60):
        net.train()
        order=trainIds[torch.randperm(len(trainIds))]
        for i in range(0,len(order),64):
            a,b=errors(net,order[i:i+64])
            opt.zero_grad(); (a+b).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            res=[errors(net,valIds[i:i+64]) for i in range(0,len(valIds),64)]
            a=np.mean([r[0].item() for r in res]); b=np.mean([r[1].item() for r in res])
        if a+b<best:
            best=a+b; bad=0; keep={k:v.clone() for k,v in net.state_dict().items()}; shown=(a,b)
        else: bad+=1
        if bad>=6: break
    print('summary error on 2023  same game',round(float(shown[0]),3),' next game',round(float(shown[1]),3))
    net.load_state_dict(keep); net.eval()
    with torch.no_grad():
        vec=torch.cat([net(plays[i:i+64].float().to(device),off[i:i+64].to(device),de[i:i+64].to(device))[0].cpu() for i in range(0,n*2,64)])
    return {(gid,team):vec[2*i+side] for i,(gid,h,a) in enumerate(zip(g.game_id,g.home_team,g.away_team)) for side,team in enumerate((h,a))}

vecs=gameVectors()
hist={}; margins={}
def rating(team):
    m=margins.get(team,[])[-16:]
    return sum(m)/(len(m)+4)
def sequence(team):
    h=hist.get(team,[])[-K:]
    x=torch.zeros(K,260); empty=torch.ones(K,dtype=torch.bool)
    for i,(vec,margin,opp,atHome) in enumerate(reversed(h)):
        x[i]=torch.cat([vec,torch.tensor([margin/14,opp/7,i/K,atHome])])
        empty[i]=False
    empty[0]=False
    return x,empty

seqs=[]; masks=[]
for r in g.itertuples():
    a=sequence(r.home_team); b=sequence(r.away_team)
    seqs.append(torch.stack([a[0],b[0]])); masks.append(torch.stack([a[1],b[1]]))
    ra=rating(r.home_team); rb=rating(r.away_team)
    atHome=0 if r.location=='Neutral' else 1
    for team,opp,margin,flag in ((r.home_team,rb,r.margin,atHome),(r.away_team,ra,-r.margin,-atHome)):
        hist.setdefault(team,[]).append((vecs[(r.game_id,team)],margin,opp,flag))
    margins.setdefault(r.home_team,[]).append(r.margin)
    margins.setdefault(r.away_team,[]).append(-r.margin)
a=sequence('KC'); b=sequence('SF')
seqs.append(torch.stack([a[0],b[0]])); masks.append(torch.stack([a[1],b[1]]))
seqs=torch.stack(seqs); masks=torch.stack(masks)

adj=np.r_[D['adj'],D['next_adj'][None]]
home=np.r_[(g.location!='Neutral').astype(float).values,1.0]
tr=np.where((season>=2017)&(season<=2022))[0]; va=np.where(season==2023)[0]; te=np.where(season>=2024)[0]
extra=torch.from_numpy(adj[:,:6]/(adj[tr,:6].std(0)+1e-9)).float() if useRidge else torch.zeros(n+1,6)
flags=torch.from_numpy(home).float()
scores=torch.tensor((g[['home_score','away_score']].values-22)/10).float()

class TeamNet(nn.Module):
    def __init__(self,d=128):
        super().__init__()
        self.inp=nn.Sequential(nn.Dropout(0.3),nn.Linear(260,d))
        layer=nn.TransformerEncoderLayer(d,4,d*2,0.3,activation='gelu',batch_first=True,norm_first=True)
        self.enc=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.cross=nn.MultiheadAttention(d,4,0.3,batch_first=True)
        self.norm=nn.LayerNorm(d)
        self.head=nn.Sequential(nn.Linear(d*2+7,64),nn.GELU(),nn.Dropout(0.3),nn.Linear(64,3))
    def forward(self,x,empty,flag,extra):
        a,b=x[:,0],x[:,1]; ma,mb=empty[:,0],empty[:,1]
        a=self.enc(self.inp(a),src_key_padding_mask=ma)
        b=self.enc(self.inp(b),src_key_padding_mask=mb)
        ca=self.norm(a+self.cross(a,b,b,key_padding_mask=mb)[0])
        cb=self.norm(b+self.cross(b,a,a,key_padding_mask=ma)[0])
        pool=lambda z,m:(z*(~m)[...,None]).sum(1)/(~m).sum(1,keepdim=True)
        za,zb=pool(ca,ma),pool(cb,mb)
        one=self.head(torch.cat([za,zb,flag[:,None],extra],1))
        two=self.head(torch.cat([zb,za,-flag[:,None],-extra],1))
        mu=torch.stack([one[:,0],two[:,0]],1)
        sd=nn.functional.softplus(torch.stack([one[:,1],two[:,1]],1))+0.3
        rho=0.8*torch.tanh((one[:,2]+two[:,2])/2)
        return mu,sd,rho

def nll(mu,sd,rho,y):
    u=(y-mu)/sd
    q=(u[:,0]**2+u[:,1]**2-2*rho*u[:,0]*u[:,1])/(1-rho**2)
    return (sd.log().sum(1)+0.5*(1-rho**2).log()+0.5*q).mean()

def predict(net,ids):
    net.eval()
    with torch.no_grad():
        mu,sd,rho=net(seqs[ids].to(device),masks[ids].to(device),flags[ids].to(device),extra[ids].to(device))
    return mu.cpu(),sd.cpu(),rho.cpu()

margin=g.margin.values.astype(float)
runs=[]
for seed in range(1 if quick else 5):
    torch.manual_seed(seed)
    net=TeamNet().to(device)
    opt=torch.optim.AdamW(net.parameters(),3e-4,weight_decay=0.1)
    best=1e9; bad=0
    for epoch in range(3 if quick else 60):
        net.train()
        order=torch.from_numpy(tr)[torch.randperm(len(tr))]
        for i in range(0,len(order),32):
            ids=order[i:i+32]
            out=net(seqs[ids].to(device),masks[ids].to(device),flags[ids].to(device),extra[ids].to(device))
            loss=nll(*out,scores[ids].to(device))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1)
            opt.step()
        score=nll(*predict(net,va),scores[va]).item()
        if score<best:
            best=score; bad=0
            keep=predict(net,np.arange(n+1))
        else: bad+=1
        if bad>=8: break
    mu=keep[0]
    print('seed',seed,'2023 miss',round(float(np.abs((mu[va,0]-mu[va,1]).numpy()*10-margin[va]).mean()),2),flush=True)
    runs.append(keep)

mu=torch.stack([r[0] for r in runs]).mean(0).numpy()*10+22
sd=torch.stack([r[1] for r in runs]).mean(0).numpy()*10
rho=torch.stack([r[2] for r in runs]).mean(0).numpy()
pred=mu[:,0]-mu[:,1]

R=D['adj']/(D['adj'][tr].std(0)+1e-9); N=D['next_adj'][None]/(D['adj'][tr].std(0)+1e-9)
fit=lambda a:Ridge(a,fit_intercept=False).fit(R[tr],margin[tr])
alpha=min([0.1,1,3,10,30,100,300],key=lambda a:np.abs(fit(a).predict(R[va])-margin[va]).mean())
ridge=fit(alpha).predict(R)

rng=np.random.default_rng(0)
for name,ids in (('2023',va),('2024+',te)):
    a=np.abs(pred[ids]-margin[ids]); b=np.abs(ridge[ids]-margin[ids])
    d=a-b
    boot=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(4000)]
    print(name,'transformer',round(a.mean(),2),'ridge',round(b.mean(),2),'line',round(float(np.abs(g.spread_line.values[ids]-margin[ids]).mean()),2),'diff interval',np.percentile(boot,[2.5,97.5]).round(2))

spread=math.sqrt(sd[n,0]**2+sd[n,1]**2-2*rho[n]*sd[n,0]*sd[n,1])
win=0.5*(1+math.erf((mu[n,1]-mu[n,0])/spread/math.sqrt(2)))
print(f'SF {mu[n,1]:.1f} (+-{sd[n,1]:.1f})  KC {mu[n,0]:.1f} (+-{sd[n,0]:.1f})  SF wins {win:.0%}  ridge KC margin {fit(alpha).predict(N)[0]:+.1f}')