"""D.9 multi-horizon quote simulation and purged direct net-return models."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import early_movement as old
from early_movement import d,v,T,pl,np,json,pd,time,uuid,draws,diag,prev,DIR,sklearn
from sklearn.linear_model import Ridge

SOURCE=Path("reports/early_v12d8_de998ce8594e4ff2953641d13fa75a8c")
PLAN=Path("docs/plans/V1.2D.9_DIRECTIONAL_EDGE.md")
H=(5,15,30,60)
DELAYS=(200,500,1000)
RULES=("Momentum","Reverse","Forward","Crossing","Direct","Selective")


def quotes(t,b,a,s,latency,horizons,excursions=False):
    """Vectorized D.8 fill assumptions, sorted daily tick arrays."""
    if len(t)==0 or np.any(np.diff(t)<0):
        raise ValueError("invalid timestamps")
    bad=np.r_[0,np.cumsum(~np.isfinite(b)|~np.isfinite(a)|(b<=0)|(a<b))]
    gap=np.r_[0,np.cumsum(np.diff(t)>30000)]
    i=t.searchsorted(s+latency)
    ok=i<len(t)
    i=np.minimum(i,len(t)-1)
    ok &= t[i]-s<=2000
    data={T:s,"entry":np.where(ok,t[i],-1)}
    for h in horizons:
        end=t[i]+1000*h
        j=t.searchsorted(end,"right")-1
        valid=ok&(end<=t[-1])&(end-t[j]<=2000)&(bad[j+1]==bad[i])&(gap[j]==gap[i])
        data[f"end{h}"]=np.where(valid,end,-1)
        data[f"L{h}"]=np.where(valid,b[j]-a[i]-1.,np.nan)
        data[f"S{h}"]=np.where(valid,b[i]-a[j]-1.,np.nan)
        if excursions and h in H:
            up=np.full(len(s),np.nan)
            down=up.copy()
            for k in np.flatnonzero(valid):
                part=slice(i[k],j[k]+1)
                mid=(a[part]+b[part])/2
                up[k]=mid.max()-mid[0]
                down[k]=mid[0]-mid.min()
            data[f"up{h}"]=up
            data[f"down{h}"]=down
            data[f"spread{h}"]=np.where(valid,(a[i]-b[i]+a[j]-b[j])/2,np.nan)
    return pd.DataFrame(data)


def inputs():
    files=json.loads((SOURCE/"complete.json").read_text())["checks"]
    if v.sha(SOURCE/"alerts.parquet")!=files["alerts.parquet"]:
        raise ValueError("altered archive")
    a=pl.read_parquet(SOURCE/"alerts.parquet")
    f=prev.DATA/"features.parquet"
    if v.sha(f)!=json.loads((old.SOURCE/"config.json").read_text())["inputs"][f.name]:
        raise ValueError("altered features")
    z=pl.read_parquet(f).filter(pl.col("risk40")&(pl.col("distance")<25))
    t=z[T].to_numpy()
    stamps=a[T].to_numpy()
    if not (d.stamp("2025-12-01")<=t[0]<=t[-1]<d.stamp("2026-10-01") and
            np.all(np.diff(t)>0) and np.all(np.diff(stamps)>0) and np.isin(stamps,t).all()):
        raise ValueError("scope")
    ny=pd.to_datetime(t,unit="ms",utc=True).tz_convert("America/New_York")
    phase=2*np.pi*(ny.hour*60+ny.minute)/1440
    z=z.with_columns(pl.Series("sin_ny",np.sin(phase)),pl.Series("cos_ny",np.cos(phase)),
        *[(pl.col("session")==i).cast(pl.Int8).alias(f"session{i}") for i in range(4)],
        *[pl.col(f"past_rv_{h}s").log1p().alias(f"log_rv{h}") for h in (15,60,300)])
    targets=[]
    paths={lag:[] for lag in DELAYS}
    for day in json.loads((prev.DATA/"config.json").read_text())["days"]:
        p=diag.build.path_for(day)
        start=d.stamp(day)
        q=pl.read_parquet(p,columns=["time_msc","bid","ask"]).sort("time_msc",maintain_order=True)
        args=[q[c].to_numpy() for c in q.columns]
        if not start<=args[0][0]<=args[0][-1]<start+86400000:
            raise ValueError(day)
        s=t[(t>=start)&(t<start+86400000)]
        targets.append(quotes(*args,s,200,H))
        signals=stamps[(stamps>=start)&(stamps<start+86400000)]
        if len(signals):
            for lag in DELAYS:
                paths[lag].append(quotes(*args,signals,lag,range(1,61) if lag==200 else H,True))
    y=pd.concat(targets,ignore_index=True)
    data={lag:pd.concat(rows,ignore_index=True) for lag,rows in paths.items()}
    if not np.array_equal(t,y[T]) or not all(np.array_equal(stamps,x[T]) for x in data.values()):
        raise ValueError("misalignment")
    for col,name in [("L60","long_net"),("S60","short_net")]:
        if not np.allclose(data[200][col],a[name].to_numpy(),equal_nan=True):
            raise ValueError("D.8 mismatch")
    return z.select(DIR).to_numpy(),y,pd.DataFrame(a.to_dict(as_series=False)),data


def split(t,end,month):
    a,b=[d.stamp(f"2026-{i:02}-01") for i in (month-1,month)]
    valid=end>t
    return valid&(end<a),valid&(t>=a)&(end<b)


def gate(pred,truth,days):
    best=pred.max(axis=1)
    threshold=max(0.,float(np.quantile(best,.9,method="higher")))
    selected=best>threshold
    realized=np.where(pred[:,0]>=pred[:,1],truth[:,0],truth[:,1])
    ids,inv=np.unique(days,return_inverse=True)
    n=np.bincount(inv,weights=selected)
    value=np.bincount(inv,weights=selected*realized)
    idx=draws(np.zeros(len(ids)),5,2000)
    den=n[idx].sum(1)
    keep=den>0
    low=float(np.quantile(value[idx].sum(1)[keep]/den[keep],.0125)) if keep.any() else None
    enabled=bool(selected.sum()>=30 and (n>0).sum()>=10 and low is not None and low>0)
    return dict(threshold=threshold,lower=low,enabled=enabled,selected=int(selected.sum()),
                days=int((n>0).sum()))


def forecast(x,y,alerts):
    t=y[T].to_numpy()
    result=alerts[[T,"month","day","zone","Momentum","Forward","Crossing"]].copy()
    result["Reverse"]=-result.Momentum
    result["adaptive_h"]=0
    info=[]
    for month in range(3,10):
        test=alerts.month==month
        k=t.searchsorted(alerts.loc[test,T].to_numpy())
        best=0.
        for h in H:
            tr,ca=split(t,y[f"end{h}"].to_numpy(),month)
            target=y[[f"L{h}",f"S{h}"]].to_numpy()
            model=d.make_pipeline(d.SimpleImputer(strategy="median",keep_empty_features=True),
                                  d.StandardScaler(),Ridge(alpha=100))
            model.fit(x[tr],target[tr])
            rule=gate(model.predict(x[ca]),target[ca],t[ca]//86400000)
            raw=model.predict(x[k])
            result.loc[test,f"predL{h}"]=raw[:,0]
            result.loc[test,f"predS{h}"]=raw[:,1]
            side=np.where(raw[:,0]>=raw[:,1],1,-1)
            result.loc[test,f"Direct{h}"]=side
            result.loc[test,f"Selective{h}"]=np.where(rule["enabled"]&(raw.max(1)>rule["threshold"]),side,0)
            if rule["enabled"] and rule["lower"]>best:
                best=rule["lower"]
                result.loc[test,"adaptive_h"]=h
            info.append(dict(month=month,h=h,train=int(tr.sum()),cal=int(ca.sum()),test=int(test.sum()),**rule))
        print("fold",month,flush=True)
    return result,pd.DataFrame(info)


def save(out,name,df):
    d.atomic(out/name,pl.DataFrame(df.to_dict("list")))


def run():
    start=time.monotonic()
    out=d.R/("directional_v12d9_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    d.atomic(out/"config.json",dict(source=str(SOURCE),features=DIR,cache=str(prev.DATA),ticks=str(d.TICKS),
        alpha=100,latencies=list(DELAYS),horizons=list(H),threads=6,seed=42,code=v.sha(Path(__file__)),
        plan=v.sha(PLAN),versions=[sklearn.__version__,np.__version__,pl.__version__]))
    x,y,a,data=inputs()
    for lag,frame in data.items():
        save(out,f"quotes_{lag}.parquet",frame)
    scores,folds=forecast(x,y,a)
    save(out,"signals.parquet",scores)
    save(out,"folds.csv",folds)
    d.atomic(out/"complete.json",dict(seconds=time.monotonic()-start,alerts=len(a),
        hashes={p.name:v.sha(p) for p in out.iterdir()}))


if __name__=="__main__":
    run()
