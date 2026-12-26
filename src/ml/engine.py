import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.neural_network import MLPClassifier

FEATURES=['side','spread','ticks','up','down','r','abs_r','r2','volatility_ratio','spread_ratio']
for prefix,windows in [('velocity',[1,5,10,30,60]),('acceleration',[1,5,10,30]),('brownian',[5,10,30,60]),('recovery',[5,10,30,60]),('rv',[30,60,300,900]),('efficiency',[60,300,900]),('tick_frequency',[1,5,10,30,60]),('imbalance',[1,5,10,30,60]),('shock_frequency',[300,900,1800,3600]),('body_ratio',[5,10,30,60,300,900]),('atr',[60,300,900])]:
    FEATURES += [f'{prefix}_{w}' for w in windows]
FEATURES += ['er_1_60','er_1_300','er_5_300','er_10_300','er_30_900','er_60_900']
FEATURES += [f'ema_{s}_{n}_{k}' for s in (60,300,900) for n in (20,50,200) for k in ('distance','slope')]
COUNTS=['signal_count','fixed_count','brownian_count','reversal_count','continuation_count']
KEY=['available_ms','side']; LABEL=['entry_ms','exit_ms','target_pnl','target_profitable','target_tp_first','target_reason','target_mfe','target_mae','target_duration']+[f'target_return_{h}s' for h in (30,60,300,600)]
RAW=list(dict.fromkeys(KEY+FEATURES+LABEL+['family','mode','window','threshold','impulse_direction']))

def aggregate(d):
    d=d.copy()
    if d[KEY+LABEL[:5]].isna().any().any(): raise ValueError('Missing key or primary label')
    if ((d.entry_ms<d.available_ms)|(d.exit_ms<d.entry_ms)|(~d.side.isin([-1,1]))|(~np.isfinite(d.target_pnl))|(d.target_profitable!=(d.target_pnl>0))).any(): raise ValueError('Invalid label or timestamps')
    g=d.groupby(KEY,sort=False)
    if (g[LABEL+[x for x in FEATURES if x not in KEY]].nunique(dropna=False)>1).any().any(): raise ValueError('Conflicting duplicate features or labels')
    for name,col,val in [('fixed_count','family','fixed'),('brownian_count','family','brownian'),('reversal_count','mode','reversal'),('continuation_count','mode','continuation')]: d[name]=(d[col]==val).astype('int32')
    g=d.groupby(KEY,sort=False); counts=g[COUNTS[1:]].sum(); counts['signal_count']=g.size()
    out=d.drop_duplicates(KEY).set_index(KEY).drop(columns=COUNTS[1:]).join(counts).reset_index()
    return out[KEY+[x for x in FEATURES if x not in KEY]+COUNTS+LABEL].sort_values(KEY)

def matrix(d):
    return d[FEATURES+COUNTS].replace([np.inf,-np.inf],np.nan).to_numpy(dtype=np.float32)

def models():
    def scaled(m): return make_pipeline(SimpleImputer(strategy='constant',fill_value=0),StandardScaler(),m)
    return {'logistic':scaled(LogisticRegression(max_iter=250)), 'hgb_classifier':HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,early_stopping=False,random_state=42), 'hgb_regressor':HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,early_stopping=False,random_state=42), 'mlp':scaled(MLPClassifier(hidden_layer_sizes=(32,16),max_iter=25,early_stopping=False,random_state=42))}

def portfolio(d,score,threshold):
    q=d[['available_ms','side','entry_ms','exit_ms','target_pnl']].copy(); q['score']=score
    q=q[q.score>=threshold].sort_values(['available_ms','score','side'],ascending=[True,False,True]); end=-1; chosen=[]
    for r in q.itertuples():
        if r.available_ms>end: chosen.append(r.Index); end=r.exit_ms
    return q.loc[chosen].copy()

def metrics(p):
    x=np.asarray(p,dtype=float); equity=np.r_[0,np.cumsum(x)]; loss=-x[x<0].sum()
    return dict(n=len(x),pnl=float(x.sum()),expectancy=float(x.mean()) if len(x) else None,profit_factor=float(x[x>0].sum()/loss) if loss else None,win_rate=float((x>0).mean()) if len(x) else None,max_drawdown=float((np.maximum.accumulate(equity)-equity).max()))

def split(d,start,end):
    # All labels, including 600s counterfactual, must end before boundary.
    return (d.available_ms<start)&(d.entry_ms+600000<start)&(d.exit_ms<start), (d.available_ms>=start)&(d.available_ms<end)&(d.entry_ms+600000<end)&(d.exit_ms<end)
