import os, sys, urllib.request
import numpy as np, pandas as pd, torch, torch.nn as nn

url='https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{}.csv.gz'
cols=['game_id','season','play_id','play_type','posteam','home_team','down','ydstogo','yardline_100','score_differential','game_seconds_remaining','yards_gained','epa','interception','fumble_lost']
types=['pass','run','punt','field_goal','kickoff','extra_point']
quick='--quick' in sys.argv
trainYears=[2022] if quick else list(range(2016,2023))
valYear=2023
L=224

def load(year):
    file=f'{year}.csv.gz'
    if not os.path.exists(file): urllib.request.urlretrieve(url.format(year),file)
    p=pd.read_csv(file,usecols=cols,low_memory=False)
    p=p[p.play_type.isin(types)&p.posteam.notna()].sort_values(['game_id','play_id'])
    games=[]
    for _,d in p.groupby('game_id'):
        d=d.iloc[:L-1]
        kind=d.play_type.map(types.index).values
        state=np.stack([d.down.fillna(0)/4,d.ydstogo.fillna(0).clip(0,30)/10,d.yardline_100.fillna(50)/100,
            d.score_differential.fillna(0).clip(-28,28)/14,d.game_seconds_remaining.fillna(0)/3600,
            (d.posteam==d.home_team),d.down.isna()],1).astype('float32')
        yards=d.yards_gained.fillna(0).values
        turnover=(d.interception.fillna(0)+d.fumble_lost.fillna(0)).clip(0,1).values
        result=np.c_[np.eye(len(types))[kind],yards.clip(-15,50)/10,d.epa.fillna(0).clip(-7,7)/1.5,turnover].astype('float32')
        n=len(d)
        x=np.zeros((L,7+result.shape[1]),'float32')
        x[:n,:7]=state
        x[1:n+1,7:]=result
        target=np.full((L,3),-100)
        target[:n,0]=kind
        target[:n,1]=np.digitize(yards,[-2,1,4,7,10,15,25])
        target[:n,2]=turnover
        games.append((x,target,n+1))
    return games

def stack(games):
    x=torch.from_numpy(np.stack([a for a,_,_ in games]))
    target=torch.from_numpy(np.stack([b for _,b,_ in games])).long()
    size=torch.tensor([c for _,_,c in games])
    return x,target,size

class PlayEncoder(nn.Module):
    def __init__(self,d=128,layers=4,heads=4):
        super().__init__()
        self.inp=nn.Linear(16,d)
        self.pos=nn.Parameter(torch.randn(L,d)*0.02)
        layer=nn.TransformerEncoderLayer(d,heads,d*4,0.1,activation='gelu',batch_first=True,norm_first=True)
        self.enc=nn.TransformerEncoder(layer,layers,norm=nn.LayerNorm(d),enable_nested_tensor=False)
        self.heads=nn.ModuleList([nn.Linear(d,6),nn.Linear(d,8),nn.Linear(d,2)])
    def forward(self,x):
        n=x.shape[1]
        mask=torch.triu(torch.ones(n,n,dtype=torch.bool,device=x.device),1)
        z=self.enc(self.inp(x)+self.pos[:n],mask=mask)
        return z,[h(z) for h in self.heads]

def lossOf(out,target):
    return [nn.functional.cross_entropy(o.flatten(0,1),target[...,i].flatten()) for i,o in enumerate(out)]

def baseline(train,val):
    x,t,_=train; vx,vt,_=val
    result=[]
    down=(x[...,0]*4).round().long(); vdown=(vx[...,0]*4).round().long()
    for i,n in enumerate([6,8,2]):
        ok=t[...,i]>=0
        count=torch.ones(5,n)
        count.index_put_((down[ok],t[...,i][ok]),torch.ones(ok.sum()),accumulate=True)
        prob=(count/count.sum(1,keepdim=True)).log()
        vok=vt[...,i]>=0
        result.append(nn.functional.nll_loss(prob[vdown[vok]],vt[...,i][vok]).item())
    return result

def main():
    torch.manual_seed(0)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    train=stack([g for y in trainYears for g in load(y)])
    val=stack(load(valYear))
    print('device',device,'train games',len(train[0]),'val games',len(val[0]))
    print('baseline by down  type yards turnover',np.round(baseline(train,val),4))
    net=PlayEncoder().to(device)
    print('params',sum(p.numel() for p in net.parameters()))
    opt=torch.optim.AdamW(net.parameters(),3e-4,weight_decay=0.05)
    best=1e9; bad=0
    for epoch in range(3 if quick else 60):
        net.train()
        order=torch.randperm(len(train[0]))
        for i in range(0,len(order),16):
            ids=order[i:i+16]
            _,out=net(train[0][ids].to(device))
            loss=sum(lossOf(out,train[1][ids].to(device)))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1)
            opt.step()
        net.eval()
        with torch.no_grad():
            outs=[net(val[0][i:i+32].to(device))[1] for i in range(0,len(val[0]),32)]
            out=[torch.cat([o[k].cpu() for o in outs]) for k in range(3)]
            scores=[l.item() for l in lossOf(out,val[1])]
        print(epoch,'val type yards turnover',np.round(scores,4),flush=True)
        if sum(scores)<best:
            best=sum(scores); bad=0
            torch.save(net.state_dict(),'play_encoder.pt')
        else: bad+=1
        if bad>=5: break

if __name__=='__main__': main()