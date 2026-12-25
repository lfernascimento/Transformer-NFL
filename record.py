exec(open('sim.py').read().split("print('\\nreplay")[0])

sched=reg[(reg.season==2026)&reg.result.notna()]
power,qb,base,men=state(2026)
wins,_=run(power,qb,base,men,sched,{},playoffs=False)

fixed=power+qb*qbCoef+base@playerCoef
h=sched.home_team.map(t).values; a=sched.away_team.map(t).values
pick=fixed[h]-fixed[a]+homeCoef*(sched.location!='Neutral').values
done=sched.result.values!=0
right=((pick>0)==(sched.result.values>0))[done]

def record(w,l,d): return f'{w}-{l}'+(f'-{d}' if d else '')
rows=[]
for i,team in enumerate(teams):
    mine=np.r_[sched.result[sched.home_team==team].values,-sched.result[sched.away_team==team].values]
    won=(mine>0).sum(); lost=(mine<0).sum(); tied=(mine==0).sum(); n=len(mine)
    w=int(round(wins[:,i].mean()))
    rows.append((team,record(w,n-w,0),record(won,lost,tied),won+0.5*tied-wins[:,i].mean()))
table=pd.DataFrame(rows,columns=['team','simulated','real','diff']).sort_values('diff',ascending=False)
table.to_csv('record.csv',index=False)
print('\n2026 from before week 1 against what happened')
print(table.round(1).to_string(index=False))
print(f'\nwinner picked right {right.sum()} of {len(right)} ({right.mean():.0%})')
print(f'home team always wins {(sched.result.values[done]>0).mean():.0%}')
line=sched.spread_line.values
print(f'closing line, week by week {((line>0)==(sched.result.values>0))[done&(line!=0)].mean():.0%}')