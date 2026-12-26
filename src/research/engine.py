"""Daily, bounded-memory quote research. No trading or raw-data writes."""
import numpy as np


def quality(t, bid, ask, gap_ms=30000):
    valid = np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid)
    delta = np.diff(t)
    return dict(rows=len(t), invalid=int((~valid).sum()), reversals=int((delta<0).sum()), same_timestamp=int((delta==0).sum()), max_gap_ms=int(delta.max()) if len(delta) else 0, gaps=int((delta>gap_ms).sum())), valid


def features(t, bid, ask, seconds, gap_ms=30000):
    """Observed buckets only; no forward fill. Returns within contiguous quote segments."""
    if not len(t): return {}
    mid=(bid+ask)/2
    bucket=t//(seconds*1000)*(seconds*1000)
    starts=np.r_[0,np.flatnonzero(np.diff(bucket))+1]
    ends=np.r_[starts[1:]-1,len(t)-1]
    d=np.diff(mid,prepend=mid[0]); d[np.diff(t,prepend=t[0])>gap_ms]=0
    spread=ask-bid
    out={'time_msc':bucket[starts], 'tick_count':ends-starts+1,
         'spread_mean':np.add.reduceat(spread,starts)/(ends-starts+1),
         'spread_max':np.maximum.reduceat(spread,starts),
         'spread_min':np.minimum.reduceat(spread,starts),
         'uptick_count':np.add.reduceat((d>0).astype(int),starts),
         'downtick_count':np.add.reduceat((d<0).astype(int),starts),
         'realized_variation_points':np.sqrt(np.add.reduceat(d*d,starts))}
    for prefix,p in [('mid',mid),('bid',bid),('ask',ask)]:
        for name,val in [('open',p[starts]),('close',p[ends]),('high',np.maximum.reduceat(p,starts)),('low',np.minimum.reduceat(p,starts))]: out[f'{prefix}_{name}']=val
    return out


def dynamics(t, mid, horizons=(1,5,10,30,60), gap_ms=30000):
    """Backward as-of returns, no lookahead, no crossing gaps; max reference staleness 1s."""
    result={}
    segment=np.cumsum(np.diff(t,prepend=t[0])>gap_ms) if len(t) else np.array([])
    for h in horizons:
        target=t-h*1000; idx=np.searchsorted(t,target,side='right')-1
        safe=np.maximum(idx,0)
        ok=(idx>=0)&(target-t[safe]<=1000)&(segment==segment[safe]) if len(t) else np.array([],dtype=bool)
        v=(mid[ok]-mid[safe[ok]])/h
        result[h]=dict(samples=len(v), median_abs_velocity=float(np.median(abs(v))) if len(v) else None,p95_abs_velocity=float(np.percentile(abs(v),95)) if len(v) else None)
    return result
