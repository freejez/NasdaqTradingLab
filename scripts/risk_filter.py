"""D.10 historical adverse path and equal-exposure risk study."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import directional_edge as edge
from directional_edge import T,d,v,pl,np,pd,json,uuid,time,prev,diag,save,draws
from shock_robustness import spaced

PLAN=Path("docs/plans/V1.2D.10_RISK_FILTER.md")
FILTERS=["Random","Technical","ClockRV","MotionClockRV","Open","RV"]
ALERTS=FILTERS[1:4]


def recent(t,fire):
    source=t[fire]
    return source.searchsorted(t,"right")>source.searchsorted(t-60000,"right")


def match(frame):
    t=frame[T].to_numpy()
    rv=frame.past_rv_60s.to_numpy()
    side=frame.Momentum.to_numpy()
    session=frame.session.to_numpy()
    free=~frame.Technical.to_numpy()&(rv>0)
    pairs=np.full(len(t),-1,dtype=np.int64)
    for i in np.flatnonzero(frame.Technical_quiet.to_numpy()&(rv>0)):
        a,b=t.searchsorted(t[i]-1800000),t.searchsorted(t[i]-62000,"right")
        ix=np.flatnonzero(free[a:b]&(side[a:b]==side[i])&(session[a:b]==session[i]))+a
        if not len(ix):
            continue
        dist=np.abs(np.log(rv[ix]/rv[i]))
        j=dist.argmin()
        if dist[j]<=np.log(1.10):
            pairs[i]=t[ix[j]]
            free[ix[j]]=False
    return pairs


def path_stats(t,b,a,s):
    frame=edge.quotes(t,b,a,s,200,[60])
    i=t.searchsorted(s+200)
    j=t.searchsorted(frame.end60.to_numpy(),"right")-1
    k=t.searchsorted(s)-1
    if np.any(k<0):
        raise ValueError("no prior quote")
    spread=a-b
    dt=np.diff(t)
    arr=np.full((len(s),5),np.nan)
    for n in np.flatnonzero(frame.end60.to_numpy()>0):
        l,r=i[n],j[n]
        sl=slice(l,r+1)
        arr[n]=[a[l]-b[sl].min(),a[sl].max()-b[l],spread[sl].max(),
                (r-l+1)/60,max(dt[l:r].max(initial=0),t[l]+60000-t[r])]
    for name,val in zip(["long_mae","short_mae","peak","ticks_s","gap_ms"],arr.T):
        frame[name]=val
    frame["origin_spread"]=spread[k]
    frame["widen"]=frame.peak-frame.origin_spread
    return frame


def inputs():
    source=edge.SOURCE
    path=source/"predictions.parquet"
    if v.sha(path)!=json.loads((source/"complete.json").read_text())["checks"][path.name]:
        raise ValueError("D.8 checksum")
    f=prev.DATA/"features.parquet"
    if v.sha(f)!=json.loads((edge.old.SOURCE/"config.json").read_text())["inputs"][f.name]:
        raise ValueError("feature checksum")
    z=pl.read_parquet(f,columns=[T,"risk40","distance","session","past_rv_60s"]).filter(
        pl.col("risk40")&(pl.col("distance")<25))
    p=pl.read_parquet(path,columns=[T,"day","month","zone","Momentum"]+[k+"_quiet" for k in ALERTS])
    ts=z[T].to_numpy()
    if not np.array_equal(ts[ts>=d.stamp("2026-03-01")],p[T].to_numpy()) or ts[-1]>=d.stamp("2026-10-01"):
        raise ValueError("outside study")
    med={}
    for m in range(3,10):
        ix=(ts>=d.stamp(f"2026-{m-1:02}-01"))&(ts<d.stamp(f"2026-{m:02}-01"))
        med[m]=float(np.nanquantile(z["past_rv_60s"].to_numpy()[ix],.95))
    x=pd.DataFrame(p.join(z,on=T,how="left",validate="1:1").sort(T).to_dict(as_series=False))
    return x,med


def opportunities(frame,cut):
    t=frame[T].to_numpy()
    if np.any(np.diff(t)<=0) or t[0]//86400000!=t[-1]//86400000:
        raise ValueError("day ordering")
    frame=frame.copy()
    frame["baseline"]=spaced(t,np.ones(len(t),bool),62)
    for name in ALERTS:
        frame[name]=recent(t,frame[name+"_quiet"].to_numpy())
    frame["Open"]=frame.session==1
    frame["RV"]=frame.past_rv_60s>cut
    frame["Random"]=False
    frame["control"]=match(frame)
    return frame[frame.baseline|frame.Technical_quiet|frame[T].isin(frame.control)].copy()


def build():
    start=time.monotonic()
    root=d.R/("risk_v12d10_"+uuid.uuid4().hex)
    root.mkdir()
    print(root,flush=True)
    x,cuts=inputs()
    d.atomic(root/"config.json",dict(source=str(edge.SOURCE),features=str(prev.DATA),ticks=str(d.TICKS),
        plan=v.sha(PLAN),script=v.sha(Path(__file__)),quotes=v.sha(Path(edge.__file__)),rv95=cuts,
        filters=FILTERS,seed=42,threads=6,draws=10000,baseline_spacing=62,hold=60))
    rows=[]
    for i,(day,g) in enumerate(x.groupby("day")):
        date=str(pd.Timestamp(int(day),unit="D",tz="UTC").date())
        file=diag.build.path_for(date)
        q=pl.read_parquet(file,columns=["time_msc","bid","ask"]).sort("time_msc",maintain_order=True)
        if q["time_msc"][0]//86400000!=day or q["time_msc"][-1]//86400000!=day:
            raise ValueError("bad UTC day")
        keep=opportunities(g,cuts[int(g.month.iloc[0])])
        paths=path_stats(*(q[k].to_numpy() for k in q.columns),keep[T].to_numpy())
        rows.append(keep.merge(paths,on=T,validate="1:1"))
        if i%30==0:
            print(date,flush=True)
    z=pd.concat(rows,ignore_index=True)
    old=pl.read_parquet(edge.SOURCE/"alerts.parquet")
    subset=z[z.Technical_quiet]
    if not np.array_equal(subset[T],old[T].to_numpy()) or not all(
        np.allclose(subset[c],old[o].to_numpy(),equal_nan=True)
        for c,o in [("L60","long_net"),("S60","short_net")]):
        raise ValueError("historical replay mismatch")
    save(root,"paths.parquet",z)
    d.atomic(root/"complete.json",dict(seconds=time.monotonic()-start,sha=v.sha(root/"paths.parquet"),
        source_count=len(x),days=x.day.nunique()))


if __name__=="__main__":
    build()
