"""Causal features and executable quote labels. All distances in index points."""
import numpy as np
import pandas as pd

WINDOWS=(5,10,30,60)

def bar_features(bars, seconds):
    b=bars.sort_values('time').drop_duplicates('time').copy()
    b['available_ms']=(b.time.astype('int64')+seconds)*1000
    close=b.close
    tr=pd.concat([b.high-b.low,(b.high-close.shift()).abs(),(b.low-close.shift()).abs()],axis=1).max(axis=1)
    out=b[['available_ms']].copy()
    out[f'atr_{seconds}']=tr.rolling(14).mean()
    for n in (20,50,200):
        e=close.ewm(span=n,adjust=False,min_periods=n).mean()
        out[f'ema_{seconds}_{n}']=e
        out[f'ema_{seconds}_{n}_slope']=e.diff()
    out[f'bar_age_source_{seconds}']=out.available_ms
    return out

def enrich(f, bars):
    f=f.sort_values('available_ms').copy()
    # Exact elapsed-time endpoints on a regular grid, independently per segment.
    for _,g in f.groupby('segment',sort=False):
        grid=g.set_index('second').mid.reindex(range(int(g.second.min()),int(g.second.max())+1)).ffill()
        for step,w in ((1,60),(1,300),(5,300),(10,300),(30,900),(60,900)):
            den=sum((grid.shift(j)-grid.shift(j+step)).abs() for j in range(0,w,step))
            er=(grid-grid.shift(w)).abs()/den.replace(0,np.nan)
            f.loc[g.index,f'er_{step}_{w}']=er.reindex(g.second).to_numpy()
    for seconds,b in bars.items():
        names=[c for c in b if c!='available_ms']
        f=f.drop(columns=[c for c in names if c in f],errors='ignore')
        f=pd.merge_asof(f,b,on='available_ms',direction='backward',tolerance=seconds*2000)
        for n in (20,50,200):
            f[f'ema_{seconds}_{n}_distance']=f.mid-f[f'ema_{seconds}_{n}']
    return f

def events(f,cooldown=60):
    # Crossing events only, cooldown separately by family/window/threshold/direction.
    for w in WINDOWS:
        for family,col,levels in [('fixed',f'velocity_{w}',[10,20,30,50,75]),('brownian',f'brownian_{w}',[2,3,4,5])]:
            values=f[col].to_numpy()*(w if family=='fixed' else 1)
            times=f.available_ms.to_numpy(); seg=f.segment.to_numpy()
            for direction in (-1,1):
                for level in levels:
                    active=direction*values>=level
                    prev=np.r_[False,active[:-1]] & np.r_[False,seg[1:]==seg[:-1]]
                    last=-10**18
                    for i in np.flatnonzero(active & ~prev):
                        if times[i]-last<cooldown*1000: continue
                        last=times[i]
                        yield i,family,w,level,direction

def label(t,bid,ask,signal,side,latency=200,slippage=.25,commission=.5,tp=50,sl=50,horizon=600):
    e=np.searchsorted(t,signal+max(1,latency),side='left')
    if e>=len(t) or t[e]+horizon*1000>t[-1]: return None
    z=np.searchsorted(t,t[e]+horizon*1000,side='right')
    p=(bid[e:z]-ask[e] if side==1 else bid[e]-ask[e:z])-2*slippage-commission
    hits=np.flatnonzero((p>=tp)|(p<=-sl)); j=int(hits[0]) if len(hits) else len(p)-1
    reason='tp' if p[j]>=tp else 'sl' if p[j]<=-sl else 'timeout'
    out=dict(entry_ms=int(t[e]),exit_ms=int(t[e+j]),target_pnl=float(p[j]),target_profitable=int(p[j]>0),target_tp_first=int(reason=='tp'),target_reason=reason,target_mfe=float(max(0,p[:j+1].max())),target_mae=float(max(0,-p[:j+1].min())),target_duration=(t[e+j]-t[e])/1000)
    for h in (30,60,300,600):
        if h<=horizon:
            k=np.searchsorted(t[e:z],t[e]+h*1000,side='right')-1
            out[f'target_return_{h}s']=float(p[k])
    return out

def segments(t,b,a,gap=30000):
    valid=np.isfinite(b)&np.isfinite(a)&(b>0)&(a>=b)
    cuts=np.flatnonzero((np.diff(t)>gap)|~valid[:-1]|~valid[1:])+1
    return [(x,y) for x,y in zip(np.r_[0,cuts],np.r_[cuts,len(t)]) if y>x and valid[x]] if len(t) else []
