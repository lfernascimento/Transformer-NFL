import sys, math
import numpy as np, pandas as pd, torch, torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from pretrain import PlayEncoder, load

quick='--quick' in sys.argv
useRidge='--with-ridge' in sys.argv
useQB='--with-qb' in sys.argv
useWeather='--with-weather' in sys.argv
useAnchor='--anchor' in sys.argv
useHuber='--huber' in sys.argv
centerRes='--center-res' in sys.argv
useSituational='--situational' in sys.argv
useInjuries='--with-injuries' in sys.argv
useAuxEPA='--aux-epa' in sys.argv

device='cuda' if torch.cuda.is_available() else 'cpu'
K = int(next((a.split('=')[1] for a in sys.argv if a.startswith('--k=')), 16))
decay = float(next((a.split('=')[1] for a in sys.argv if a.startswith('--decay=')), 0.0))
aux_w = float(next((a.split('=')[1] for a in sys.argv if a.startswith('--aux-w=')), 0.25))
D=pd.read_pickle('data.pkl'); g=D['g']; left=D['left']
n=len(g); season=g.season.values

qb_h = D['qb_home']; qb_a = D['qb_away']
qb_hr = D['qb_home_r']; qb_ar = D['qb_away_r']
l_qb_h = D['left_qb_home']; l_qb_a = D['left_qb_away']
l_qb_hr = D['left_qb_home_r']; l_qb_ar = D['left_qb_away_r']

def weather_feats(df):
    m = len(df)
    if not useWeather:
        return np.zeros((m, 3), dtype=np.float32)
    roof = df['roof'].fillna('outdoors').astype(str).str.lower() if 'roof' in df.columns else pd.Series(['outdoors']*m)
    indoor = roof.isin(['dome', 'closed']).values.astype(np.float32)
    temp = pd.to_numeric(df['temp'], errors='coerce').fillna(70.0).values.astype(np.float32) if 'temp' in df.columns else np.full(m, 70.0, dtype=np.float32)
    wind = pd.to_numeric(df['wind'], errors='coerce').fillna(0.0).values.astype(np.float32) if 'wind' in df.columns else np.zeros(m, dtype=np.float32)
    temp_rel = ((temp - 70.0) / 20.0) * (1.0 - indoor)
    wind_rel = (wind / 15.0) * (1.0 - indoor)
    high_wind = (wind >= 15.0).astype(np.float32) * (1.0 - indoor)
    return np.stack([temp_rel, wind_rel, high_wind], axis=1).astype(np.float32)

def _safe_mean(z, mask, fallback):
    return z[mask].mean(0) if mask.any() else fallback

def gameVectors():
    enc=PlayEncoder().to(device)
    enc.load_state_dict(torch.load('play_encoder.pt',map_location=device))
    enc.eval()
    cols = ['game_id','play_id','play_type','posteam','home_team']
    if useSituational:
        cols += ['down','ydstogo','yardline_100','score_differential']
    vecs={}
    for year in range(2016,2027):
        p=pd.read_csv(f'{year}.csv.gz',usecols=cols,low_memory=False)
        p=p[p.play_type.isin(['pass','run','punt','field_goal','kickoff','extra_point'])&p.posteam.notna()].sort_values(['game_id','play_id'])
        plays={k:v for k,v in p.groupby('game_id')}
        for gid,(x,_,size) in zip(sorted(plays),load(year)):
            with torch.no_grad(): z=enc(torch.from_numpy(x)[None].to(device))[0][0].cpu()
            d=plays[gid].iloc[:size-1]
            z=z[1:size]
            if useSituational:
                down = d['down'].fillna(0).values
                ydstogo = d['ydstogo'].fillna(0).values
                yl = d['yardline_100'].fillna(50).values
                sd_v = d['score_differential'].fillna(0).values
                m_early = ((down == 1) | (down == 2)) & (np.abs(sd_v) <= 14)
                m_3rd = (down == 3) & (ydstogo >= 7)
                m_rz = yl <= 20
            for team in d.posteam.unique():
                off = torch.from_numpy(d.posteam.values==team)
                deff = ~off
                base_off = z[off].mean(0)
                base_def = z[deff].mean(0)
                if useSituational:
                    off_early = _safe_mean(z, off & torch.from_numpy(m_early), base_off)
                    off_3rd   = _safe_mean(z, off & torch.from_numpy(m_3rd),   base_off)
                    off_rz    = _safe_mean(z, off & torch.from_numpy(m_rz),    base_off)
                    def_early = _safe_mean(z, deff & torch.from_numpy(m_early), base_def)
                    def_3rd   = _safe_mean(z, deff & torch.from_numpy(m_3rd),   base_def)
                    def_rz    = _safe_mean(z, deff & torch.from_numpy(m_rz),    base_def)
                    vecs[(gid,team)] = torch.cat([off_early, off_3rd, off_rz, def_early, def_3rd, def_rz])
                else:
                    vecs[(gid,team)] = torch.cat([base_off, base_def])
        print('encoded',year,flush=True)
    return vecs

vecs=gameVectors()
hist={}; margins={}
def rating(team):
    m=margins.get(team,[])[-K:]
    return sum(m)/(len(m)+4)

VEC_DIM = 768 if useSituational else 256
IN_DIM = VEC_DIM + (6 if useQB else 4)

def sequence(team, cur_qb=None, cur_qb_r=0.0):
    h=hist.get(team,[])[-K:]
    x=torch.zeros(K,IN_DIM); empty=torch.ones(K,dtype=torch.bool)
    for i,(vec,margin,opp,atHome,past_qb,past_qb_r) in enumerate(reversed(h)):
        base = torch.cat([vec,torch.tensor([margin/14,opp/7,i/K,atHome])])
        if useQB:
            same = 1.0 if (cur_qb is not None and past_qb is not None and cur_qb == past_qb) else 0.0
            qb_diff = float(past_qb_r - cur_qb_r) * 5.0
            x[i] = torch.cat([base, torch.tensor([same, qb_diff])])
        else:
            x[i] = base
        empty[i]=False
    empty[0]=False
    return x,empty

seqs=[]; masks=[]
preSeqs={}
for r in g.itertuples():
    idx = r.Index
    if r.season>=2024 and r.season!=season[idx-1]:
        for j in D['preIds']:
            if season[j]==r.season:
                a=sequence(g.home_team[j], qb_h[j], qb_hr[j])
                b=sequence(g.away_team[j], qb_a[j], qb_ar[j])
                preSeqs[j]=(torch.stack([a[0],b[0]]),torch.stack([a[1],b[1]]))
    a=sequence(r.home_team, qb_h[idx], qb_hr[idx])
    b=sequence(r.away_team, qb_a[idx], qb_ar[idx])
    seqs.append(torch.stack([a[0],b[0]])); masks.append(torch.stack([a[1],b[1]]))
    ra=rating(r.home_team); rb=rating(r.away_team)
    atHome=0 if r.location=='Neutral' else 1
    for team,opp,margin,flag,qb,qbr in (
        (r.home_team,rb,r.margin,atHome,qb_h[idx],qb_hr[idx]),
        (r.away_team,ra,-r.margin,-atHome,qb_a[idx],qb_ar[idx]),
    ):
        hist.setdefault(team,[]).append((vecs[(r.game_id,team)],margin,opp,flag,qb,qbr))
    margins.setdefault(r.home_team,[]).append(r.margin)
    margins.setdefault(r.away_team,[]).append(-r.margin)

a=sequence('KC'); b=sequence('SF')
seqs.append(torch.stack([a[0],b[0]])); masks.append(torch.stack([a[1],b[1]]))
for r in left.itertuples():
    idx = r.Index
    a=sequence(r.home_team, l_qb_h[idx], l_qb_hr[idx])
    b=sequence(r.away_team, l_qb_a[idx], l_qb_ar[idx])
    seqs.append(torch.stack([a[0],b[0]])); masks.append(torch.stack([a[1],b[1]]))
for j in D['preIds']:
    seqs.append(preSeqs[j][0]); masks.append(preSeqs[j][1])
seqs=torch.stack(seqs); masks=torch.stack(masks)

adj=np.r_[D['adj'],D['next_adj'][None],D['leftAdj'],D['preAdj']]
home=np.r_[(g.location!='Neutral').astype(float).values,1.0,(left.location!='Neutral').astype(float).values,(g.location[D['preIds']]!='Neutral').astype(float).values]

w_g = weather_feats(g)
w_next = np.zeros((1, 3), dtype=np.float32)
w_left = weather_feats(left)
w_pre = weather_feats(g.iloc[D['preIds']])
weather = torch.from_numpy(np.r_[w_g, w_next, w_left, w_pre]).float()

def get_spread(df):
    if 'spread_line' in df.columns:
        return pd.to_numeric(df['spread_line'], errors='coerce').fillna(0.0).values.astype(np.float32)
    return np.zeros(len(df), dtype=np.float32)

anchor_all = np.r_[get_spread(g), 0.0, get_spread(left), get_spread(g.iloc[D['preIds']])]
anchor_t = torch.from_numpy(anchor_all / 10.0).float()

tr=np.where((season>=2017)&(season<=2022))[0]; va=np.where(season==2023)[0]; te=np.where(season>=2024)[0]

if useInjuries:
    INJ = pd.read_pickle('injuries_feats.pkl')
    inj_all = np.r_[INJ['g'], np.zeros((1, 4), dtype=np.float32), INJ['left'], INJ['pre']]
    inj_t = torch.from_numpy(inj_all / (inj_all[tr].std(0) + 1e-6)).float()

extra_dim = 6 + (3 if useWeather else 0) + (4 if useInjuries else 0)
ridge_feat = torch.from_numpy(adj[:,:6]/(adj[tr,:6].std(0)+1e-9)).float() if useRidge else torch.zeros(len(home),6)
extra = ridge_feat
if useWeather:
    extra = torch.cat([extra, weather], dim=1)
if useInjuries:
    extra = torch.cat([extra, inj_t], dim=1)

flags=torch.from_numpy(home).float()
scores=torch.tensor((g[['home_score','away_score']].values-22)/10).float()

if useAuxEPA:
    aux_raw = pd.read_pickle('aux_epa.pkl')
    aux_epa = torch.from_numpy(aux_raw / (aux_raw[tr].std(0) + 1e-6)).float()
else:
    aux_epa = torch.zeros(len(g), 2)

class TeamNet(nn.Module):
    def __init__(self,d=128):
        super().__init__()
        self.inp=nn.Sequential(nn.Dropout(0.3),nn.Linear(IN_DIM,d))
        layer=nn.TransformerEncoderLayer(d,4,d*2,0.3,activation='gelu',batch_first=True,norm_first=True)
        self.enc=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.cross=nn.MultiheadAttention(d,4,0.3,batch_first=True)
        self.norm=nn.LayerNorm(d)
        self.head=nn.Sequential(nn.Linear(d*2+1+extra_dim,64),nn.GELU(),nn.Dropout(0.3),nn.Linear(64,3))
        self.aux_head=nn.Linear(d*2+1+extra_dim,2)
    def forward(self,x,empty,flag,extra,anc=None):
        a,b=x[:,0],x[:,1]; ma,mb=empty[:,0],empty[:,1]
        a=self.enc(self.inp(a),src_key_padding_mask=ma)
        b=self.enc(self.inp(b),src_key_padding_mask=mb)
        ca=self.norm(a+self.cross(a,b,b,key_padding_mask=mb)[0])
        cb=self.norm(b+self.cross(b,a,a,key_padding_mask=ma)[0])
        if decay > 0:
            # posição 0 é o jogo mais recente, posição K-1 o mais antigo
            w = torch.exp(-decay * torch.arange(x.size(2), device=x.device).float())[None, :, None]
            pool = lambda z, m: (z * (~m)[..., None] * w).sum(1) / ((~m)[..., None] * w).sum(1).clamp(min=1e-6)
        else:
            pool = lambda z, m: (z * (~m)[..., None]).sum(1) / (~m).sum(1, keepdim=True)
        za,zb=pool(ca,ma),pool(cb,mb)
        f_one=torch.cat([za,zb,flag[:,None],extra],1)
        f_two=torch.cat([zb,za,-flag[:,None],-extra],1)
        one=self.head(f_one)
        two=self.head(f_two)
        aux_pred=(self.aux_head(f_one)-self.aux_head(f_two))*0.5
        mu=torch.stack([one[:,0],two[:,0]],1)
        if useAnchor and anc is not None:
            shift = torch.stack([anc * 0.5, -anc * 0.5], 1)
            mu = mu + shift
        sd=nn.functional.softplus(torch.stack([one[:,1],two[:,1]],1))+0.3
        rho=0.8*torch.tanh((one[:,2]+two[:,2])/2)
        return mu,sd,rho,aux_pred

def loss_fn(mu,sd,rho,aux_pred,y,y_aux=None):
    u=(y-mu)/sd
    q=(u[:,0]**2+u[:,1]**2-2*rho*u[:,0]*u[:,1])/(1-rho**2)
    base = (sd.log().sum(1)+0.5*(1-rho**2).log()+0.5*q).mean()
    if useHuber:
        pred_m = mu[:,0] - mu[:,1]
        true_m = y[:,0] - y[:,1]
        base = base + 0.5 * F.smooth_l1_loss(pred_m, true_m, beta=0.5)
    if useAuxEPA and y_aux is not None:
        base = base + aux_w * F.smooth_l1_loss(aux_pred, y_aux, beta=0.5)
    return base

def predict(net,ids):
    net.eval()
    with torch.no_grad():
        mu,sd,rho,_=net(seqs[ids].to(device),masks[ids].to(device),flags[ids].to(device),extra[ids].to(device),anchor_t[ids].to(device))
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
            out=net(seqs[ids].to(device),masks[ids].to(device),flags[ids].to(device),extra[ids].to(device),anchor_t[ids].to(device))
            loss=loss_fn(*out,scores[ids].to(device),aux_epa[ids].to(device))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1)
            opt.step()
        net.eval()
        with torch.no_grad():
            va_out=net(seqs[va].to(device),masks[va].to(device),flags[va].to(device),extra[va].to(device),anchor_t[va].to(device))
            score=loss_fn(*va_out,scores[va].to(device),aux_epa[va].to(device)).item()
        if score<best:
            best=score; bad=0
            keep=predict(net,np.arange(len(home)))
        else: bad+=1
        if bad>=8: break
    mu=keep[0]
    print('seed',seed,'2023 miss',round(float(np.abs((mu[va,0]-mu[va,1]).numpy()*10-margin[va]).mean()),2),flush=True)
    runs.append(keep)

mu=torch.stack([r[0] for r in runs]).mean(0).numpy()*10+22
sd=torch.stack([r[1] for r in runs]).mean(0).numpy()*10
rho=torch.stack([r[2] for r in runs]).mean(0).numpy()

if centerRes and useAnchor:
    # Remove apenas o viés médio aprendido no treino (sem espiar 2023/2024+)
    bias = float(((mu[tr,0] - mu[tr,1]) - g.spread_line.values[tr]).mean())
    print(f'centering residual: removing train bias of {bias:+.3f} pts')
    mu[:,0] -= bias * 0.5
    mu[:,1] += bias * 0.5

pred=mu[:,0]-mu[:,1]
spread_line = g.spread_line.values.astype(float)

R=D['adj']/(D['adj'][tr].std(0)+1e-9); N=D['next_adj'][None]/(D['adj'][tr].std(0)+1e-9)
fit=lambda a:Ridge(a,fit_intercept=False).fit(R[tr],margin[tr])
alpha=min([0.1,1,3,10,30,100,300],key=lambda a:np.abs(fit(a).predict(R[va])-margin[va]).mean())
ridge=fit(alpha).predict(R)

# Predicted margin distribution from bivariate (mu, sd, rho)
pred_sd = np.sqrt(sd[:,0]**2 + sd[:,1]**2 - 2*rho*sd[:,0]*sd[:,1])
_erf = np.vectorize(math.erf)
pred_win_prob = 0.5 * (1.0 + _erf(pred / (pred_sd * math.sqrt(2.0))))
y_win = (margin > 0).astype(float)
decided = margin != 0

def boot_ci(diff_arr, rng, n_boot=4000):
    boot = np.array([diff_arr[rng.integers(0, len(diff_arr), len(diff_arr))].mean() for _ in range(n_boot)])
    return np.percentile(boot, [2.5, 97.5])

rng = np.random.default_rng(0)
eps = 1e-7
for name, ids in (('2023', va), ('2024+', te)):
    ae_tf = np.abs(pred[ids] - margin[ids])
    ae_rg = np.abs(ridge[ids] - margin[ids])
    ae_vg = np.abs(spread_line[ids] - margin[ids])
    avg_sd = float(pred_sd[ids].mean())

    # Probabilistic metrics per game (negative diffs mean TF beats Vegas)
    dec = decided[ids]
    p_tf = np.clip(pred_win_prob[ids][dec], eps, 1 - eps)
    p_vg = np.clip(0.5 * (1.0 + _erf(spread_line[ids][dec] / (avg_sd * math.sqrt(2.0)))), eps, 1 - eps)
    y_d = y_win[ids][dec]

    brier_tf_v = (p_tf - y_d) ** 2
    brier_vg_v = (p_vg - y_d) ** 2
    ll_tf_v = -(y_d * np.log(p_tf) + (1 - y_d) * np.log(1 - p_tf))
    ll_vg_v = -(y_d * np.log(p_vg) + (1 - y_d) * np.log(1 - p_vg))
    nll_tf_v = 0.5 * np.log(2 * np.pi * pred_sd[ids]**2) + (margin[ids] - pred[ids])**2 / (2 * pred_sd[ids]**2)
    nll_vg_v = 0.5 * np.log(2 * np.pi * avg_sd**2) + (margin[ids] - spread_line[ids])**2 / (2 * avg_sd**2)

    print(
        f"{name} | MAE: tf={ae_tf.mean():.3f} ridge={ae_rg.mean():.3f} line={ae_vg.mean():.3f} "
        f"vs_ridge={boot_ci(ae_tf-ae_rg, rng).round(3)} | "
        f"Brier={brier_tf_v.mean():.4f} LogLoss={ll_tf_v.mean():.4f} mNLL={nll_tf_v.mean():.3f} avgSD={avg_sd:.2f}"
    )
    print(
        f"      vs Vegas (SD={avg_sd:.2f}) 95% CI (TF-Vegas, <0 wins): "
        f"MAE={boot_ci(ae_tf-ae_vg, rng).round(3)} "
        f"Brier={boot_ci(brier_tf_v-brier_vg_v, rng).round(4)} "
        f"LogLoss={boot_ci(ll_tf_v-ll_vg_v, rng).round(4)} "
        f"mNLL={boot_ci(nll_tf_v-nll_vg_v, rng).round(3)}"
    )

spread=math.sqrt(sd[n,0]**2+sd[n,1]**2-2*rho[n]*sd[n,0]*sd[n,1])
win=0.5*(1+math.erf((mu[n,1]-mu[n,0])/spread/math.sqrt(2)))
print(f'SF {mu[n,1]:.1f} (+-{sd[n,1]:.1f})  KC {mu[n,0]:.1f} (+-{sd[n,0]:.1f})  SF wins {win:.0%}  ridge KC margin {fit(alpha).predict(N)[0]:+.1f}')
a=n+1; b=a+len(left)
pd.to_pickle(dict(allMu=mu[:n],allSd=sd[:n],allRho=rho[:n],preMu=mu[b:],preSd=sd[b:],preRho=rho[b:],mu=mu[a:b],sd=sd[a:b],rho=rho[a:b],left=left,withRidge=useRidge,withQB=useQB,withWeather=useWeather,withAnchor=useAnchor,withHuber=useHuber,centerRes=centerRes,withSituational=useSituational,withInjuries=useInjuries,withAuxEPA=useAuxEPA,aux_w=aux_w,K=K,decay=decay),'pred.pkl')
print('saved pred.pkl with',len(left),'games left')