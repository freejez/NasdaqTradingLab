"""Causal window index and executable quote targets (index points)."""
import numpy as np
SCALES=((1,60),(5,60),(30,60),(60,120))
CHANNELS=['r','velocity_5','velocity_30','acceleration_5','brownian_30','rv_60','spread','tick_frequency_5','imbalance_5','recovery_30','efficiency_60','body_ratio_5']
BARRIERS=((.5,.5),(1,.5),(1,1),(1.5,1),(2,1),(3,1.5))

def window_indices(times,segments,signal,step,count):
    endpoints=signal-np.arange(count-1,-1,-1,dtype=np.int64)*step*1000
    idx=np.searchsorted(times,endpoints,side='right')-1
    if np.any(idx<0): return None
    if np.any(endpoints-times[idx]>2000) or np.any(segments[idx]!=segments[idx[-1]]): return None
    return idx

def targets(t,b,a,signal,side,atr,latency=200,slippage=.25,commission=.5):
    e=np.searchsorted(t,signal+latency); end=t[e]+600000 if e<len(t) else 0
    if e>=len(t) or end>t[-1] or t[e]-signal>2000: return None
    z=np.searchsorted(t,end,side='right'); tt=t[e:z]; bb=b[e:z]; aa=a[e:z]
    if np.any(np.diff(t[max(0,e-1):z])>30000) or np.any(~np.isfinite(bb)|~np.isfinite(aa)|(bb<=0)|(aa<bb)): return None
    p=(bb-aa[0] if side==1 else bb[0]-aa)-2*slippage-commission
    out={'entry_ms':int(tt[0]),'label_end_ms':int(end),'mfe':float(max(0,p.max())),'mae':float(max(0,-p.min()))}
    for h in (5,15,30,60,300,600):
        k=np.searchsorted(tt,tt[0]+h*1000,side='right')-1
        if tt[0]+h*1000-tt[k]>2000: return None
        out[f'return_{h}s']=float(p[k])
    # Realized volatility on a regular one-second midquote grid.
    k=np.searchsorted(tt,tt[0]+np.arange(601)*1000,side='right')-1
    out['future_rv']=float(np.linalg.norm(np.diff((bb[k]+aa[k])/2)))
    for j,(tp,sl) in enumerate(BARRIERS):
        # Floor avoids barriers narrower than typical round-trip friction.
        tp=max(3.,atr*tp); sl=max(3.,atr*sl)
        hits=np.flatnonzero((p>=tp)|(p<=-sl)); k=int(hits[0]) if len(hits) else len(p)-1
        prefix=f'b{j+1}_'; out.update({prefix+'tp':tp,prefix+'sl':sl,prefix+'pnl':float(p[k]),prefix+'exit_ms':int(tt[k]),prefix+'reason':'tp' if p[k]>=tp else 'sl' if p[k]<=-sl else 'timeout'})
    return out

def load_window(directory,day,row,scale):
    from pathlib import Path
    d=Path(directory)/day
    x=np.load(d/'channels.npy',mmap_mode='r'); times=np.load(d/'times.npy',mmap_mode='r'); seg=np.load(d/'segments.npy',mmap_mode='r')
    idx=window_indices(times,seg,int(row['available_ms']),*scale)
    if idx is None: return None
    return np.asarray(x[idx],dtype=np.float32)
