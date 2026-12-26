"""Tick-based impulse event study; all prices in index points."""
import numpy as np

GRID={1:[2,3,5,8,10],5:[3,5,10,15,20],10:[5,10,15,20,30],30:[10,15,20,30,50],60:[10,20,30,50,75]}
H=np.array([5,10,15,30,60,120,300,600])
B=np.array([3,5,10,15,20,30,50])
METRICS=['n','tp','sl','timeout','wins','sum_pnl','gross_profit','gross_loss','sum_mfe','sum_mae','sum_duration','sum_future_move']

def signals(t,mid,w,threshold,direction,cooldown_ms):
    past=np.searchsorted(t,t-w*1000,side='right')-1
    move=direction*(mid-mid[np.maximum(past,0)])
    active=(past>=0)&(move>=threshold)
    candidates=np.flatnonzero(active & ~np.r_[False,active[:-1]])
    last=-10**18
    for i in candidates:
        if t[i]-last>=cooldown_ms:
            last=t[i]; yield i

def outcomes(t,bid,ask,i,side,latency_ms,slippage,commission):
    # Strictly subsequent tick even with zero configured latency.
    e=max(i+1,int(np.searchsorted(t,t[i]+latency_ms)))
    if e>=len(t) or t[e]+H[-1]*1000>t[-1]: return None
    end=np.searchsorted(t,t[e]+H[-1]*1000,side='right')
    pnl=(bid[e:end]-ask[e] if side==1 else bid[e]-ask[e:end])-2*slippage-commission
    hi=np.maximum.accumulate(pnl); lo=np.maximum.accumulate(-pnl)
    tp=np.searchsorted(hi,B); sl=np.searchsorted(lo,B)
    first=np.minimum(tp[:,None],sl[None,:]); out=[]
    mid=(bid[e:end]+ask[e:end])/2
    for h in H:
        k=int(np.searchsorted(t[e:end],t[e]+h*1000,side='right')-1)
        hit=first<=k; winhit=hit&(tp[:,None]<sl[None,:]); losshit=hit&~winhit
        j=np.minimum(first,k); v=pnl[j]
        shape=v.shape
        broad=lambda x: np.broadcast_to(x,shape)
        out.append(np.stack([np.ones(shape),winhit,losshit,~hit,v>0,v,np.maximum(v,0),np.maximum(-v,0),broad(max(0,hi[k])),broad(max(0,lo[k])),(t[e+j]-t[e])/1000,broad(side*(mid[k]-mid[0]))],axis=-1))
    return np.array(out)

def study(t,bid,ask,gap_ms=30000,cooldown_ms=60000,latency_ms=100,slippage=0.,commission=0.):
    result={}
    valid=np.isfinite(bid)&np.isfinite(ask)&(bid>0)&(ask>=bid)
    if np.any(np.diff(t)<0): raise ValueError('Unordered timestamps')
    # Invalid quotes break segments; no interpolation across gaps.
    cuts=np.flatnonzero((np.diff(t)>gap_ms)|~valid[:-1]|~valid[1:])+1
    for a,z in zip(np.r_[0,cuts],np.r_[cuts,len(t)]):
        if z-a<2 or not valid[a]: continue
        ts=t[a:z]; b=bid[a:z]; q=ask[a:z]; mid=(b+q)/2
        for w,thresholds in GRID.items():
            for threshold in thresholds:
                for direction in (1,-1):
                    for i in signals(ts,mid,w,threshold,direction,cooldown_ms):
                        for mode,side in [('continuation',direction),('reversal',-direction)]:
                            v=outcomes(ts,b,q,i,side,latency_ms,slippage,commission)
                            if v is not None:
                                key=(w,threshold,direction,mode)
                                if key not in result: result[key]=np.zeros_like(v)
                                result[key]+=v
    return result

def rows(result):
    for (w,threshold,direction,mode),arr in result.items():
        for hidx,h in enumerate(H):
            for pidx,p in enumerate(B):
                for sidx,s in enumerate(B):
                    d=dict(zip(METRICS,map(float,arr[hidx,pidx,sidx])))
                    n=d['n']; loss=d['gross_loss']
                    yield dict(window=w,threshold=threshold,direction=direction,mode=mode,horizon=int(h),tp_points=int(p),sl_points=int(s),**d,expectancy=d['sum_pnl']/n,win_rate=d['wins']/n,profit_factor=d['gross_profit']/loss if loss else None)
