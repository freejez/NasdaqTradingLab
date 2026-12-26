import numpy as np
from research.conditional import signals

def trade(t,b,a,i,c,latency=200,slip=.25,commission=.5):
    e=max(i+1,int(np.searchsorted(t,t[i]+latency)))
    if e>=len(t) or t[e]+600000>t[-1]: return None
    k=np.searchsorted(t,t[e]+c['horizon']*1000,side='right')
    side=c['direction']*(1 if c['mode']=='continuation' else -1)
    pnl=(b[e:k]-a[e] if side==1 else b[e]-a[e:k])-2*slip-commission
    hits=np.flatnonzero((pnl>=c['tp_points'])|(pnl<=-c['sl_points']))
    j=int(hits[0]) if len(hits) else len(pnl)-1
    return dict(signal_ms=int(t[i]),entry_ms=int(t[e]),exit_ms=int(t[e+j]),pnl=float(pnl[j]),reason=('tp' if pnl[j]>=c['tp_points'] else 'sl') if len(hits) else 'timeout')

def day(t,b,a,candidates,seed,replicates):
    if np.any(np.diff(t)<0): raise ValueError('Unordered ticks')
    valid=np.isfinite(b)&np.isfinite(a)&(b>0)&(a>=b)
    cuts=np.flatnonzero((np.diff(t)>30000)|~valid[:-1]|~valid[1:])+1
    rng=np.random.default_rng(seed); trades=[]; benchmarks=[]
    for x,z in zip(np.r_[0,cuts],np.r_[cuts,len(t)]):
        if z-x<2 or not valid[x]: continue
        ts,bs,asks=t[x:z],b[x:z],a[x:z]; mid=(bs+asks)/2
        for c in candidates:
            for i in signals(ts,mid,c['window'],c['threshold'],c['direction'],60000):
                r=trade(ts,bs,asks,i,c)
                if r is None: continue
                trades.append(dict(candidate=c['id'],**r))
                # Uniform clock-time controls within the same recorded hour and segment.
                hour=ts[i]//3600000*3600000
                lo=max(hour,int(ts[0])+c['window']*1000); hi=min(hour+3599999,int(ts[-1])-601000)
                if hi<lo: continue
                for rep,clock in enumerate(rng.integers(lo,hi+1,size=replicates)):
                    j=int(np.searchsorted(ts,clock)); q=trade(ts,bs,asks,j,c)
                    if q is not None: benchmarks.append(dict(candidate=c['id'],replicate=rep,signal_ms=r['signal_ms'],pnl=q['pnl'],actual=r['pnl']))
    return trades,benchmarks

def bootstrap(values,rng,n=2000,block=5):
    v=np.asarray(values,float); size=len(v)
    if not size: return np.array([])
    starts=rng.integers(0,size,size=(n,(size+block-1)//block))
    idx=(starts[:,:,None]+np.arange(block))%size
    return v[idx.reshape(n,-1)[:,:size]].sum(axis=1)
