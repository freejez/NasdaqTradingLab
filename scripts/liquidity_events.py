"""Event-window spread, duration and recovery. Public schedule proxy only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import calendar_liquidity as study
from calendar_liquidity import d,v,T,pl,pd,np,json,time,uuid,diag,save,NY
from sklearn.linear_model import Ridge

FAMILIES={
    "FOMC":["fomc","fed-interest-rate"],
    "Payrolls":["nonfarm-payrolls","unemployment-rate"],
    "CPI":["consumer-price-index"],
    "PPI":["producer-price-index","ppi-"],
    "PCE":["pce-price"],
    "GDP":["gross-domestic-product","gdp-"],
    "Claims":["jobless-claims"],
    "Retail":["retail-sales"],
    "Activity":["pmi","manufacturing","industrial-production","durable-goods"],
    "Energy":["eia-","baker-hughes"],
    "Auction":["auction"],
    "Positioning":["cftc-"],
    "CentralBank":["fed-","federal-reserve"]
}
CONTROLS=["baseline","pre_mean","pre_peak","pre_ticks","sin_ny","cos_ny"]
PROXY=["importance","count"]+["family_"+k for k in FAMILIES]


def family(codes):
    return next((k for k,terms in FAMILIES.items() if any(token in codes for token in terms)),"Other")


def second_peaks(t,spread,e):
    # A second includes the standing quote at its left edge and ticks in [left,right).
    left=e+np.arange(-300,300)*1000
    k=t.searchsorted(left,"left")-1
    if np.any(k<0) or t[-1]<e+300000:
        return None
    peak=np.where(left-t[k]<=5000,spread[k],np.nan)
    l,r=t.searchsorted([e-300000,e+300000])
    np.fmax.at(peak,(t[l:r]-left[0])//1000,spread[l:r])
    return peak if np.isfinite(peak).all() else None


def measure(peak):
    base=float(np.median(peak[:240]))
    post=peak[300:]
    wide=post>=base+1-1e-9
    ix=np.flatnonzero(wide[:60])
    duration=np.nan
    censor=False
    if len(ix):
        first=ix[0]
        normal=post[first+1:]<=base+.25+1e-9
        stable=np.flatnonzero(np.convolve(normal.astype(int),np.ones(10,dtype=int),"valid")==10)
        if len(stable) and stable[0]+1<=240:
            duration=int(stable[0]+1)
        else:
            duration=240
            censor=True
    return dict(baseline=base,pre_mean=peak[240:300].mean(),pre_peak=peak[240:300].max(),
                release_mean=post[:60].mean(),release_peak=post[:60].max(),
                after_mean=post[60:].mean(),wide_seconds=int(wide.sum()),widened=int(bool(len(ix))),
                duration=duration,censored=int(censor))


def windows(events):
    ts=events.cluster_ms.to_numpy()
    if not np.all(np.diff(ts)>0):
        raise ValueError("unordered schedule")
    events=events.copy()
    events["overlap"]=np.minimum(np.r_[10**9,np.diff(ts)],np.r_[np.diff(ts),10**9])<600000
    events["date"]=pd.to_datetime(ts,unit="ms",utc=True).strftime("%Y-%m-%d")
    rows=[]
    dates=set(json.loads((study.prev.DATA/"config.json").read_text())["days"])
    for day,group in events.groupby("date"):
        if day in dates:
            q=pl.read_parquet(diag.build.path_for(day),columns=["time_msc","bid","ask"]).sort("time_msc",maintain_order=True)
            t,b,a=[q[k].to_numpy() for k in q.columns]
            ok=np.isfinite(b)&np.isfinite(a)&(b>0)&(a>=b)
            t,spread=t[ok],(a-b)[ok]
        for row in group.to_dict("records"):
            e=row["cluster_ms"]
            peak=second_peaks(t,spread,e) if day in dates else None
            row.update(family=family(row["codes"]),valid=peak is not None)
            if peak is not None:
                local=pd.Timestamp(e,unit="ms",tz="UTC").tz_convert(NY)
                phase=2*np.pi*(local.hour*60+local.minute)/1440
                row.update(**measure(peak),pre_ticks=int(t.searchsorted(e)-t.searchsorted(e-60000)),
                           sin_ny=np.sin(phase),cos_ny=np.cos(phase))
            rows.append(row)
    result=pd.DataFrame(rows)
    for k in FAMILIES:
        result["family_"+k]=(result.family==k).astype(int)
    return result


def forecast(frame):
    rows=[]
    predictions=[]
    for month in range(3,10):
        start=d.stamp(f"2026-{month:02}-01")
        end=d.stamp(f"2026-{month+1:02}-01")
        for target,cap in [("wide_seconds",300),("duration",240)]:
            data=frame[frame.valid&frame[target].notna()]
            a=data[data.cluster_ms+300000<start]
            b=data[(data.cluster_ms>=start)&(data.cluster_ms+300000<end)]
            if not len(b) or len(a)<2:
                raise ValueError("empty event fold")
            result=b[["date","cluster_ms","family","overlap",target]].copy().rename(columns={target:"actual"})
            result["month"]=month
            result["target"]=target
            result["Mean"]=a[target].mean()
            for model,cols in [("PreSpread",CONTROLS),("FamilyProxy",CONTROLS+PROXY)]:
                clf=d.make_pipeline(d.StandardScaler(),Ridge(alpha=20))
                result[model]=np.clip(clf.fit(a[cols],a[target]).predict(b[cols]),0,cap)
            predictions.append(result)
            rows.append(dict(month=month,target=target,train=len(a),test=len(b)))
    return pd.concat(predictions,ignore_index=True),pd.DataFrame(rows)


def run():
    start=time.monotonic()
    root=d.R/("liquidity_events_v12d12_"+uuid.uuid4().hex)
    root.mkdir()
    print(root,flush=True)
    d.atomic(root/"config.json",dict(script=v.sha(Path(__file__)),protocol=v.sha(study.PLAN),
        controls=CONTROLS,proxy=PROXY,priority=FAMILIES,alpha=20,threads=6,seed=42,
        calendar=str(study.prev.DATA/"schedule.csv"),ticks=str(d.TICKS),verified=False))
    frame=windows(study.schedule())
    pred,folds=forecast(frame)
    metrics=[]
    for target,g in pred.groupby("target"):
        dates,idx=np.unique(g.date,return_inverse=True)
        boot=np.random.default_rng(42).integers(len(dates),size=(10000,len(dates)))
        counts=np.bincount(idx)[boot].sum(1)
        for k in ("Mean","PreSpread","FamilyProxy"):
            err=g[k]-g.actual
            delta=err.abs()-(g.PreSpread-g.actual).abs()
            lo,hi=np.quantile(np.bincount(idx,weights=delta)[boot].sum(1)/counts,[.025,.975])
            metrics.append(dict(target=target,model=k,n=len(g),days=len(dates),
                mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),delta_mae=delta.mean(),low=lo,high=hi))
    groups=[]
    for subset,x in [("all",frame[frame.valid]),("isolated",frame[frame.valid&~frame.overlap])]:
        for name,g in [("Total",x),*x.groupby("family")]:
            groups.append(dict(subset=subset,family=name,n=len(g),days=g.date.nunique(),
                multi=int((g["count"]>1).sum()),pre=g.pre_mean.mean(),release=g.release_mean.mean(),
                after=g.after_mean.mean(),median_peak=g.release_peak.median(),widened=int(g.widened.sum()),
                rate=g.widened.mean(),wide_seconds=g.wide_seconds.mean(),duration50=g.duration.median(),
                duration90=g.duration.quantile(.9),censored=int(g.censored.sum())))
    for name,x in [("windows",frame),("predictions",pred),("folds",folds),
                   ("metrics",pd.DataFrame(metrics)),("families",pd.DataFrame(groups))]:
        save(root,name+".csv",x)
    d.atomic(root/"complete.json",dict(seconds=time.monotonic()-start,scheduled=len(frame),valid=int(frame.valid.sum())))


if __name__=="__main__":
    run()
