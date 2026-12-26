import os
import numpy as np, pandas as pd, torch, torch.nn as nn
from pretrain import PlayEncoder, load

device='cuda' if torch.cuda.is_available() else 'cpu'
K=16
D=pd.read_pickle('data.pkl'); g=D['g']
n=len(g); season=g.season.values

def gameVectors():
    enc=PlayEncoder().to(device)
    enc.load_state_dict(torch.load('play_encoder.pt',map_location=device))
    enc.eval()
    vecs={}
    for year in range(2016,2027):
        p=pd.read_csv(f'{year}.csv.gz',usecols=['game_id','play_id','play_type','posteam','home_team'],low_memory=False)
        p=p[p.play_type.isin(['pass','run','punt','field_goal','kickoff','extra_point'])&p.posteam.notna()].sort_values(['game_id','play_id'])
        plays={k:v for k,v in p.groupby('game_id')}
        for gid,(x,_,size) in zip(sorted(plays),load(year)):
            with torch.no_grad(): z=enc(torch.from_numpy(x)[None].to(device))[0][0].cpu()
            d=plays[gid].iloc[:size-1]
            z=z[1:size]
            for team in d.posteam.unique():
                off=torch.from_numpy(d.posteam.values==team)
                vecs[(gid,team)]=torch.cat([z[off].mean(0),z[~off].mean(0)])
        print('encoded',year,flush=True)
    return vecs

if os.path.exists('vecs.pt'): vecs=torch.load('vecs.pt')
else:
    vecs=gameVectors()
    torch.save(vecs,'vecs.pt')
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
seqs=torch.stack(seqs); masks=torch.stack(masks)

tr=np.where((season>=2017)&(season<=2022))[0]; va=np.where(season==2023)[0]; te=np.where(season>=2024)[0]
extra=torch.from_numpy(D['adj'][:,:6]/(D['adj'][tr,:6].std(0)+1e-9)).float()
flags=torch.from_numpy((g.location!='Neutral').astype(float).values).float()
scores=torch.tensor((g[['home_score','away_score']].values-22)/10).float()
epa=D['aux'][:,[0,1,4,5]]
epa=torch.from_numpy((epa-epa[tr].mean(0))/epa[tr].std(0)).float().reshape(-1,2,2)
margin=g.margin.values.astype(float)

class TeamNet(nn.Module):
    def __init__(self,d=128):
        super().__init__()
        self.inp=nn.Sequential(nn.Dropout(0.3),nn.Linear(260,d))
        layer=nn.TransformerEncoderLayer(d,4,d*2,0.3,activation='gelu',batch_first=True,norm_first=True)
        self.enc=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.cross=nn.MultiheadAttention(d,4,0.3,batch_first=True)
        self.norm=nn.LayerNorm(d)
        self.head=nn.Sequential(nn.Linear(d*2+7,64),nn.GELU(),nn.Dropout(0.3),nn.Linear(64,3))
        self.duel=nn.Sequential(nn.Linear(d*2+7,64),nn.GELU(),nn.Dropout(0.3),nn.Linear(64,2))
    def forward(self,x,empty,flag,extra):
        a,b=x[:,0],x[:,1]; ma,mb=empty[:,0],empty[:,1]
        a=self.enc(self.inp(a),src_key_padding_mask=ma)
        b=self.enc(self.inp(b),src_key_padding_mask=mb)
        ca=self.norm(a+self.cross(a,b,b,key_padding_mask=mb)[0])
        cb=self.norm(b+self.cross(b,a,a,key_padding_mask=ma)[0])
        pool=lambda z,m:(z*(~m)[...,None]).sum(1)/(~m).sum(1,keepdim=True)
        za,zb=pool(ca,ma),pool(cb,mb)
        xa=torch.cat([za,zb,flag[:,None],extra],1); xb=torch.cat([zb,za,-flag[:,None],-extra],1)
        one=self.head(xa); two=self.head(xb)
        duels=torch.stack([self.duel(xa),self.duel(xb)],1)
        mu=torch.stack([one[:,0],two[:,0]],1)
        sd=nn.functional.softplus(torch.stack([one[:,1],two[:,1]],1))+0.3
        rho=0.8*torch.tanh((one[:,2]+two[:,2])/2)
        return mu,sd,rho,duels

def nll(mu,sd,rho,y):
    u=(y-mu)/sd
    q=(u[:,0]**2+u[:,1]**2-2*rho*u[:,0]*u[:,1])/(1-rho**2)
    return (sd.log().sum(1)+0.5*(1-rho**2).log()+0.5*q).mean()

def predict(net,ids):
    net.eval()
    with torch.no_grad():
        mu,sd,rho,duels=net(seqs[ids].to(device),masks[ids].to(device),flags[ids].to(device),extra[ids].to(device))
    return mu.cpu(),sd.cpu(),rho.cpu(),duels.cpu()

def train(weight,seed):
    torch.manual_seed(seed)
    net=TeamNet().to(device)
    opt=torch.optim.AdamW(net.parameters(),3e-4,weight_decay=0.1)
    best=1e9; bad=0
    for epoch in range(60):
        net.train()
        order=torch.from_numpy(tr)[torch.randperm(len(tr))]
        for i in range(0,len(order),32):
            ids=order[i:i+32]
            mu,sd,rho,duels=net(seqs[ids].to(device),masks[ids].to(device),flags[ids].to(device),extra[ids].to(device))
            loss=nll(mu,sd,rho,scores[ids].to(device))+weight*((duels-epa[ids].to(device))**2).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1)
            opt.step()
        out=predict(net,va)
        score=nll(*out[:3],scores[va]).item()
        if score<best:
            best=score; bad=0
            keep=predict(net,np.arange(n))
        else: bad+=1
        if bad>=8: break
    mu=keep[0]
    return ((mu[:,0]-mu[:,1]).numpy()*10, keep[3].numpy())

weights=[0,0.1,0.3,1.0]; seeds=5
done=pd.read_pickle('aux_runs.pkl') if os.path.exists('aux_runs.pkl') else {}
for weight in weights:
    for seed in range(seeds):
        if (weight,seed) in done: continue
        done[weight,seed]=train(weight,seed)
        pd.to_pickle(done,'aux_runs.pkl')
        print('weight',weight,'seed',seed,'2023 miss',round(float(np.abs(done[weight,seed][0][va]-margin[va]).mean()),3),flush=True)

pred={w:np.mean([done[w,s][0] for s in range(seeds)],0) for w in weights}
duel={w:np.mean([done[w,s][1] for s in range(seeds)],0) for w in weights}
rng=np.random.default_rng(0)
def interval(d): return np.percentile([d[rng.integers(0,len(d),len(d))].mean() for _ in range(4000)],[2.5,97.5]).round(3)
print()
for w in weights:
    out=f'weight {w:<4}'
    for name,ids in (('2023',va),('2024+',te)):
        e=np.abs(pred[w]-margin)[ids]; base=np.abs(pred[0]-margin)[ids]
        out+=f'   {name} {e.mean():.3f} {interval(e-base)}'
    print(out)
best=min(weights[1:],key=lambda w:np.abs(pred[w]-margin)[va].mean())
print('weight chosen on 2023:',best)
target=epa.numpy()
print('duel error on 2024+ (1.000 = no better than the average):',round(float(((duel[best]-target)[te]**2).mean()/(target[te]**2).mean()),3))