"""D.3 sealed-period-safe rehearsal on September 2026 only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import train_shocks as d
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.research.adaptive import events
from src.research.regime.engine import features
from src.ml.temporal import window_indices
from shock_robustness import spaced
from predictive_quality_core import POLICIES
import joblib, json, hashlib, time, uuid
import numpy as np
import pandas as pd
import polars as pl

FROZEN=d.R/"shock_v12d2_63ab30e69c114394880e37323ca6710d/frozen"
PLAN=Path("docs/plans/V1.2D.3_INDEPENDENT_VALIDATION.md")
T=d.T
NAMES=["Ensemble_raw","LogTechnical_isotonic"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load():
    m=json.loads((FROZEN/"manifest.json").read_text())
    if m["features"]!={k:d.GROUPS[k] for k in m["members"]} or m["horizons"]!=list(d.core.H):
        raise ValueError("feature or horizon mismatch")
    models=[]
    for h in d.core.H:
        file=FROZEN/f"{h}.joblib"
        if sha(file)!=m["sha256"][file.name]:
            raise ValueError("bundle checksum")
        models.append(joblib.load(file))
    return m,models


def past(t,b,a,s):
    # Left insertion excludes even ticks exactly at the prediction endpoint.
    mid=(b+a)/2
    bad=np.r_[0,np.cumsum(~np.isfinite(b)|~np.isfinite(a)|(b<=0)|(a<b))]
    gap=np.r_[0,np.cumsum(np.diff(t)>30000)]
    limit,coverage=POLICIES["balanced"]
    out={}
    for h in d.core.H:
        rv=np.full(len(s),np.nan)
        ew=rv.copy()
        for start in range(0,len(s),512):
            idx=np.arange(start,min(start+512,len(s)))
            grid=s[idx,None]+np.arange(-h,1)*1000
            k=t.searchsorted(grid,"left")-1
            l,r=k[:,0],k[:,-1]
            age=grid-t[k]
            valid=((l>=0)&(bad[r+1]==bad[l])&(gap[r]==gap[l])&
                   (age[:,0]<=limit)&(age[:,-1]<=limit)&(age.max(1)<=10000)&
                   ((age<=limit).mean(1)>=coverage))
            changes=np.diff(mid[k[valid]],axis=1)
            rv[idx[valid]]=np.linalg.norm(changes,axis=1)
            ew[idx[valid]]=np.sqrt(h*np.average(changes**2,axis=1,weights=np.exp(np.linspace(-4,0,h))))
        out[f"past_rv_{h}s"]=rv
        out[f"ewma_rv_{h}s"]=ew
    return out


def candidates(q):
    g=features(q)
    ts=g[T].to_numpy()
    if np.any(np.diff(ts)<=0) or (g["quote_ms"].to_numpy()>=ts).any():
        raise ValueError("noncausal quote")
    cols=[T,"segment"]+[f"{name}_{w}" for name in ("velocity","brownian") for w in (5,10,30,60)]
    f=pd.DataFrame({k:g[k].to_numpy() for k in cols})
    seg=g["segment"].to_numpy()
    indices=sorted({i for i,*_ in events(f,60)})
    ids=[i for i in indices if window_indices(ts,seg,ts[i],1,60) is not None]
    s=ts[ids]
    values=past(*(q[k].to_numpy() for k in ("time_msc","bid","ask")),s)
    return g.select(T,*d.G)[ids].with_columns(pl.Series("hour",(s//3600000)%24),
        *[pl.Series(k,v) for k,v in values.items()])


def predict(x,m,models):
    vals=[[],[]]
    arrays={k:x.select(v).to_numpy() for k,v in m["features"].items()}
    for bundle in models:
        p=[bundle[k].predict_proba(arrays[k])[:,1] for k in m["members"]]
        vals[0].append(np.mean(p,axis=0))
        vals[1].append(bundle["isotonic"].predict(p[m["members"].index("LogTechnical")]))
    result={T:x[T].to_numpy()}
    for name,v in zip(NAMES,vals):
        matrix=d.project(np.column_stack(v))
        if not np.all((matrix>=0)&(matrix<=1)) or (np.diff(matrix,axis=1)<0).any():
            raise ValueError("invalid probabilities")
        for j,h in enumerate(d.core.H):
            result[name+f"_{h}"]=matrix[:,j]
        threshold=next(r["threshold"] for r in m["thresholds"] if r["model"]==name and r["subset"]=="all")
        result[name+"_fire"]=spaced(result[T],result[name+"_60"]>threshold,m["cooldown_seconds"])
    return result


def exposure(grid,seg,h=60):
    if np.any(np.diff(grid)<=0):
        raise ValueError("duplicate or unordered dense timestamps")
    valid=np.zeros(len(grid),bool)
    valid[:-h]=(grid[h:]-grid[:-h]==1000*h)&(seg[h:]==seg[:-h])
    return grid[valid]


def evaluate(pred,grid,flags,seg):
    s=pred[T]
    starts=exposure(grid,seg)
    ok=np.isin(s,starts)
    onsets=grid[flags.astype(bool)]
    y=(onsets.searchsorted(s+60000,"right")>onsets.searchsorted(s,"right")).astype(float)
    y[~ok]=np.nan
    pred["label"]=y
    result=dict(signals=len(s),scored=int(ok.sum()),dense_s=len(grid),observed_s=len(starts),
                capped_s=np.minimum(np.diff(s[ok]),10000).sum()/1000)
    for name in NAMES:
        fire=pred[name+"_fire"]
        _,r=d.episodes(s[ok],fire[ok],onsets,60)
        result["eligible"]=int(r["eligible"])
        result[name+"_loss"]=float(np.sum((pred[name+"_60"][ok]-y[ok])**2))
        result[name+"_unknown"]=int(fire[~ok].sum())
        result[name+"_alerts"]=int(fire[ok].sum())
        for key in ("caught","false"):
            result[name+"_"+key]=int(r[key])
    return result


def decision(frame):
    n=frame.scored.to_numpy()
    totals=frame.sum(numeric_only=True)
    primary,other=NAMES
    loss=lambda k:frame[k+"_loss"].to_numpy()
    diff=loss(primary)-loss(other)
    count=len(n)
    rng=np.random.default_rng(42)
    idx=(rng.integers(count,size=(10000,(count+4)//5,1))+np.arange(5))%count
    idx=idx.reshape(10000,-1)[:,:count]
    ratio=lambda a,b:float(a/b) if b else None
    valid=n[idx].sum(1)>0
    values=diff[idx].sum(1)[valid]/n[idx].sum(1)[valid]
    ci=np.quantile(values,[.025,.975]).tolist() if len(values) else [None,None]
    out=dict(days=count,coverage=ratio(totals.scored,totals.signals),
             eligible=int(totals.eligible),hours=totals.observed_s/3600,
             delta=ratio(diff.sum(),n.sum()),ci=ci)
    for k in NAMES:
        alerts=totals[k+"_alerts"]
        false=totals[k+"_false"]
        out[k]=dict(brier=ratio(loss(k).sum(),n.sum()),
            recall=ratio(totals[k+"_caught"],totals.eligible),
            precision=ratio(alerts-false,alerts),false_hour=ratio(false,out["hours"]))
    a=out[primary]
    enough=(int((n>0).sum())>=20 and totals.eligible>=100 and (out["coverage"] or 0)>=.99)
    useful=(a["recall"] or 0)>=.5 and (a["precision"] or 0)>=.25 and a["false_hour"] is not None and a["false_hour"]<=1
    out["statistical"]="inconclusive" if not enough else ("primary" if ci[1]<0 else "comparator" if ci[0]>0 else "inconclusive")
    out["alert_targets"]=useful
    out["passes"]=useful and out["statistical"]=="primary"
    return out


def session(x,start_ms):
    return x.filter((pl.col(T)>=start_ms)&(pl.col(T)<start_ms+86400000))


def run():
    start=time.monotonic()
    m,models=load()
    dates=[str(x.date()) for x in pd.bdate_range("2026-09-01","2026-09-30")]
    out=d.R/("shock_v12d3_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    d.atomic(out/"config.json",dict(rehearsal=True,protocol=sha(PLAN),script=sha(Path(__file__)),
        manifest=sha(FROZEN/"manifest.json"),dates=dates,seed=42,threads=6,source=str(d.TICKS)))
    old=pl.read_parquet(Path(m["source"])/"2026-09/predictions_60.parquet")
    days=[]
    for date in dates:
        path=d.TICKS/"year=2026/month=09"/f"day={date[-2:]}.parquet"
        q=pl.read_parquet(path,columns=["time_msc","bid","ask"]).sort("time_msc",maintain_order=True)
        t,b,a=[q[k].to_numpy() for k in q.columns]
        start_ms=d.stamp(date)
        if not (start_ms<=t[0]<=t[-1]<start_ms+86400000):
            raise ValueError("unexpected UTC partition")
        x=session(candidates(q),start_ms)
        s=x[T].to_numpy()
        if not len(s) or s[-1]>=start_ms+86400000:
            raise ValueError("empty or out-of-day candidates")
        cut=s[len(s)//2]
        prefix=candidates(q.filter(pl.col("time_msc")<cut))
        left=x.filter(pl.col(T)<=cut)
        if not np.array_equal(left[T].to_numpy(),prefix[T].to_numpy()) or not np.allclose(
                left.select(d.F).to_numpy(),prefix.select(d.F).to_numpy(),equal_nan=True,rtol=1e-10,atol=1e-10):
            raise ValueError("prefix mismatch "+date)
        pred=predict(x,m,models)
        stats=evaluate(pred,*d.core.dense_shocks(t,b,a))
        legacy=old.filter((pl.col(T)>=start_ms)&(pl.col(T)<start_ms+86400000))
        common,i,j=np.intersect1d(s,legacy[T].to_numpy(),return_indices=True)
        stats.update(date=date,legacy=len(legacy),common=len(common),prefix_rows=len(prefix),
                     legacy_capped_s=np.minimum(np.diff(legacy[T].to_numpy()),10000).sum()/1000)
        for k in NAMES:
            err=np.abs(pred[k+"_60"][i]-legacy[k+"_projected"].to_numpy()[j])
            stats[k+"_max_diff"]=float(err.max(initial=0))
        days.append(stats)
        d.atomic(out/(date+".parquet"),pl.DataFrame(pred))
        d.atomic(out/"daily.csv",pl.DataFrame(days))
        print(date,len(s),len(common),flush=True)
    result=decision(pd.DataFrame(days))
    result.update(seconds=time.monotonic()-start,rehearsal=True)
    d.atomic(out/"complete.json",result)


if __name__=="__main__":
    run()
