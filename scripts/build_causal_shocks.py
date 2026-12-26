"""D.4 immutable daily feature cache, restricted to the research period."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import validate_shocks as v
from validate_shocks import d, np, pl, json, time, uuid, T
import argparse

H=d.core.H
SOURCE=Path(json.loads((v.FROZEN/"manifest.json").read_text())["source"])


def path_for(day):
    y,m,k=day.split("-")
    if not "2025-12-01"<=day<"2026-10-01" or d.stamp(day)<d.stamp("2025-12-01"):
        raise ValueError(day)
    return d.TICKS/f"year={y}/month={m}/day={k}.parquet"


def targets(s,grid,seg,events,h):
    valid=np.isin(s,v.exposure(grid,seg,h))
    return np.where(valid,events.searchsorted(s+1000*h,"right")>events.searchsorted(s,"right"),np.nan)


def build(day):
    q=pl.read_parquet(path_for(day),columns=["time_msc","bid","ask"]).sort("time_msc",maintain_order=True)
    t,b,a=[q[c].to_numpy() for c in q.columns]
    start=d.stamp(day)
    if not start<=t[0]<=t[-1]<start+86400000:
        raise ValueError(day)
    x=v.session(v.candidates(q),start)
    s=x[T].to_numpy()
    if not len(s) or np.any(np.diff(s)<=0):
        raise ValueError(day)
    cut=s[len(s)//2]
    prefix=v.candidates(q.filter(pl.col("time_msc")<cut))
    left=x.filter(pl.col(T)<=cut)
    if not np.array_equal(left[T].to_numpy(),prefix[T].to_numpy()) or not np.allclose(
            left.select(d.F).to_numpy(),prefix.select(d.F).to_numpy(),equal_nan=True,rtol=1e-10,atol=1e-10):
        raise ValueError("prefix mismatch "+day)
    grid,flags,seg=d.core.dense_shocks(t,b,a)
    events=grid[flags.astype(bool)]
    old=pl.read_parquet(d.MARKET/(day+".parquet"),columns=[T])[T].to_numpy()
    common=np.isin(s,old)
    labels={f"y{h}":targets(s,grid,seg,events,h) for h in H}
    if (np.diff(np.column_stack(list(labels.values())),axis=1)<0).any():
        raise ValueError("nested labels")
    frame=x.with_columns(pl.Series("legacy",common),*[pl.Series(k,y) for k,y in labels.items()])
    audit=dict(day=day,n=len(s),prefix=len(prefix),old=len(old),common=int(common.sum()),
               events=events.tolist(),seconds=len(v.exposure(grid,seg)),
               missing={k:int(np.isnan(y).sum()) for k,y in labels.items()})
    return frame,audit


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    dates=json.loads((SOURCE/"config.json").read_text())["days"]
    root=args.resume or d.R/("causal_v12d4_"+uuid.uuid4().hex)
    print(root,flush=True)
    cfg=dict(days=dates,ticks=str(d.TICKS),market=str(d.MARKET),features=d.F,threads=6,
             sources={str(p):v.sha(p) for p in [Path(__file__),Path(v.__file__),Path(d.core.__file__),
                Path("src/research/regime/engine.py"),Path("src/research/adaptive.py"),Path("src/ml/temporal.py")]},
             inputs=[[p.stat().st_size,p.stat().st_mtime_ns] for day in dates
                     for p in (path_for(day),d.MARKET/(day+".parquet"))])
    d.checkpoint(root,cfg,args.resume)
    for i,day in enumerate(dates):
        file=root/(day+".parquet")
        done=root/(day+".json")
        if done.exists() and file.exists() and json.loads(done.read_text())["sha"]==v.sha(file):
            continue
        start=time.monotonic()
        x,row=build(day)
        d.atomic(file,x)
        d.atomic(done,dict(**row,sha=v.sha(file),duration=time.monotonic()-start))
        if i%10==0:
            print(i,day,len(x),flush=True)
    d.atomic(root/"complete.json",dict(days=len(dates)))


if __name__=="__main__":
    main()
