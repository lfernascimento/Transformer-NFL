import os
import numpy as np, pandas as pd, torch
from torch import nn
exec(open('player_value.py').read().split("base=walk(")[0])

device='cuda' if torch.cuda.is_available() else 'cpu'
seeds=3; epochs=3

class Net(nn.Module):
    def __init__(self,size,d=24):
        super().__init__()
        self.player=nn.Embedding(size,d); self.side=nn.Embedding(2,d)
        nn.init.normal_(self.player.weight,0,0.1); nn.init.normal_(self.side.weight,0,0.1)
        layer=nn.TransformerEncoderLayer(d,4,2*d,dropout=0.1,batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
        self.head=nn.Linear(d,1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.register_buffer('sides',torch.tensor([0]*11+[1]*11))
    def forward(self,x):
        return self.head(self.encoder(self.player(x)+self.side(self.sides)).mean(1)).squeeze(-1)

def train(year,seed):
    torch.manual_seed(seed)
    k=season<year
    m=Ridge(300,solver='sparse_cg').fit(X[k],epa[k],sample_weight=0.5**((year-1-season[k])/2))
    seen=np.zeros(n); np.add.at(seen,a[k].ravel(),1); np.add.at(seen,b[k].ravel()-n,1)
    token=np.where(seen>=200,np.arange(n)+1,0)
    plays=np.c_[token[a],token[b-n]]
    x=torch.tensor(plays[k]); r=torch.tensor((epa[k]-m.predict(X[k])).astype('float32'))
    w=torch.tensor((0.5**((year-1-season[k])/2)).astype('float32'))
    net_=Net(n+1).to(device)
    opt=torch.optim.AdamW(net_.parameters(),lr=1e-3,weight_decay=0.1)
    for e in range(epochs):
        net_.train()
        for j in torch.randperm(len(r)).split(512):
            loss=(w[j].to(device)*(net_(x[j].to(device))-r[j].to(device))**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net_.eval()
    return net_,token,plays,m

def guess(net_,x):
    with torch.no_grad():
        return np.concatenate([net_(torch.tensor(x[i:i+4096]).to(device)).cpu().numpy() for i in range(0,len(x),4096)])

extra=np.zeros(len(preIds)); playMiss={}; done={}
if os.path.exists('player_net.pkl'): extra,playMiss,done=pd.read_pickle('player_net.pkl')
for year in years:
    for seed in range(seeds):
        if (year,seed) in done: continue
        net_,token,plays,m=train(year,seed)
        lineups={}
        for team in D['teams']:
            for side,k_ in (('off',1),('def',2)):
                top=sorted(rosters[year,team],key=lambda p_:-p_[k_])[:11]
                who=[token[col[p_[0]]] if p_[0] in col else 0 for p_ in top]
                lineups[team,side]=(who+[0]*11)[:11]
        rows_=np.where(g.season.values[preIds]==year)[0]
        sched=g.iloc[preIds[rows_]]
        home=np.array([lineups[r.home_team,'off']+lineups[r.away_team,'def'] for r in sched.itertuples()])
        away=np.array([lineups[r.away_team,'off']+lineups[r.home_team,'def'] for r in sched.itertuples()])
        extra[rows_]+=(guess(net_,home)-guess(net_,away))/seeds
        k=season==year
        if k.any():
            linear=m.predict(X[k]); more=linear+guess(net_,plays[k])
            playMiss.setdefault(year,[]).append((((epa[k]-linear)**2).mean(),((epa[k]-more)**2).mean()))
        done[year,seed]=True; pd.to_pickle((extra,playMiss,done),'player_net.pkl')
        print('done',year,'seed',seed,flush=True)

print('\nerror on each play of a season the model never saw (lower is better)')
for year,v in playMiss.items():
    v=np.array(v).mean(0)
    print(f'  {year}  simple values {v[0]:.5f}  with transformer {v[1]:.5f}')

f=features(300)
base=walk(preAdj,range(2021,2027))
choose=(s>=2021)&(s<=2023); late=s>=2024
simple=walk(np.c_[preAdj,f],range(2021,2027))
rng=np.random.default_rng(0)
def interval(d): return np.percentile([rng.choice(d,len(d)).mean() for _ in range(4000)],[2.5,97.5]).round(3)
models=(('frozen ridge',base),('+ simple player values',simple),('+ transformer only',walk(np.c_[preAdj,extra],range(2021,2027))),('+ values and transformer',walk(np.c_[preAdj,f,extra],range(2021,2027))))
for label,k in (('2021-2023',choose),('2024-2026',late)):
    j=k&(week>1); print('\n'+label)
    for name,pred in models:
        miss,right,wins=score(pred,k)
        print(f'  {name:26} miss {miss:.3f}  winners {right:.1%}  change against simple values {(np.abs(pred-y)-np.abs(simple-y))[j].mean():+.3f} {interval((np.abs(pred-y)-np.abs(simple-y))[j])}')