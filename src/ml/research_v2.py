import numpy as np
import pandas as pd

def routes(d):
    return {f'{side}_{mode}':(d.side==s)&(d[f'{mode}_count']>0) for side,s in [('buy',1),('sell',-1)] for mode in ['reversal','continuation']}

def bins(d,score,reg=False):
    edges=[-np.inf,-5,-2,0,2,5,10,np.inf] if reg else [-np.inf,.4,.45,.5,.55,.6,.65,.7,np.inf]
    q=pd.DataFrame({'bin':pd.cut(score,edges),'score':score,'pnl':d.target_pnl.to_numpy(),'win':d.target_profitable.to_numpy()})
    return q.groupby('bin',observed=True).agg(n=('pnl','size'),mean_score=('score','mean'),expectancy=('pnl','mean'),win_rate=('win','mean')).reset_index()

def boundary(d,start,end):
    return (d.available_ms>=start)&(d.available_ms<end)&(d.entry_ms+600000<end)&(d.exit_ms<end)

def choose_threshold(d,score,reg,portfolio,min_trades=50):
    candidates=[0,2,5,10] if reg else [.5,.55,.6,.65]
    best=(0.,np.inf)
    for t in candidates:
        trades=portfolio(d,score,t)
        if len(trades)>=min_trades and trades.target_pnl.sum()>best[0]: best=(trades.target_pnl.sum(),t)
    return best[1]
