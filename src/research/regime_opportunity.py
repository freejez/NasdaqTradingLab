import numpy as np
import pandas as pd

def enrich(trades, features, max_age=2000):
    f=features.sort_values('available_ms').copy()
    f['available_ms']=f.available_ms.astype('int64')
    t=trades.sort_values('signal_ms').copy(); t['signal_ms']=t.signal_ms.astype('int64')
    out=pd.merge_asof(t,f,left_on='signal_ms',right_on='available_ms',direction='backward',tolerance=max_age)
    out['feature_age_ms']=out.signal_ms-out.available_ms
    return out

def metrics(p):
    p=np.asarray(p,float); p=p[np.isfinite(p)]
    return dict(n=len(p),pnl=p.sum(),expectancy=p.mean() if len(p) else np.nan,profit_factor=p[p>0].sum()/(-p[p<0].sum()) if (p<0).any() else np.nan)

def analyze(a, columns):
    coverage=[]; quantiles=[]; perf=[]; monthly=[]
    for candidate,g in a.groupby('candidate'):
        for col in columns:
            x=g[col]; valid=x.notna(); coverage.append(dict(candidate=candidate,feature=col,n=len(g),valid=int(valid.sum()),coverage=valid.mean()))
            if pd.api.types.is_numeric_dtype(x):
                x=x.replace([np.inf,-np.inf],np.nan); q=x.quantile([0,.2,.4,.6,.8,1]); quantiles.extend(dict(candidate=candidate,feature=col,quantile=k,value=v) for k,v in q.items())
                edges=np.unique(q.dropna()); bins=pd.cut(x,edges,include_lowest=True,duplicates='drop').astype(object) if len(edges)>1 else x.astype(object)
            else: bins=x.astype(object)
            for label,h in g.assign(bucket=bins).dropna(subset=['bucket']).groupby('bucket',observed=True):
                key=dict(candidate=candidate,feature=col,bucket=str(label)); perf.append(dict(**key,**metrics(h.pnl)))
                for month,m in h.groupby(h.date.str[:7]): monthly.append(dict(**key,month=month,**metrics(m.pnl)))
    return map(pd.DataFrame,(coverage,quantiles,perf,monthly))
