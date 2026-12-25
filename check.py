from common import np,pd,D,P,g,s,y,net,prob,ridge,ridgeSpread
te=np.where((s>=2024)&(y!=0))[0]
m,d=net(P['allMu'],P['allSd'],P['allRho'])
market=g.spread_line.values
for name,q in (('transformer',prob(m[te],d[te])),('ridge',prob(ridge(D['adj'][te]),ridgeSpread)),('closing line',prob(market[te],13.5))):
    fav=np.maximum(q,1-q); right=((q>0.5)==(y[te]>0))
    print(f'\n{name}  brier {((q-(y[te]>0))**2).mean():.4f}')
    for lo,hi in ((0.5,0.6),(0.6,0.7),(0.7,0.8),(0.8,1.01)):
        k=(fav>=lo)&(fav<hi)
        if k.sum(): print(f'  said {fav[k].mean():.0%}  won {right[k].mean():.0%}  games {k.sum()}')