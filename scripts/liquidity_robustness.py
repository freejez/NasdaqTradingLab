"""D.13 paired audit on frozen D.12 predictions."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","POLARS_MAX_THREADS"):
    os.environ[key]="6"
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from calendar_liquidity import ar,d,v,T,pl,np,pd,json,time,uuid,diag,save,blocks,prev,NY,logit,transform

SOURCE=d.R/"liquidity_v12d12_cb18e7af3c1845869df95db0fdd940c1"
PLAN=Path("docs/plans/V1.2D.13_LIQUIDITY_ROBUSTNESS.md")
X=["prior","lag60"]


def audit(t,b,a,s):
    k=t.searchsorted(s)-1
    if np.any(k<0) or np.any(np.diff(t)<0):
        raise ValueError("quote ordering")
    lag=t.searchsorted(s-60000)-1
    spread=a-b
    i=np.minimum(t.searchsorted(s+200),len(t)-1)
    end=t[i]+60000
    j=t.searchsorted(end,"right")-1
    bad=np.r_[0,np.cumsum(~np.isfinite(b)|~np.isfinite(a)|(b<=0)|(a<b))]
    gap=np.r_[0,np.cumsum(np.diff(t)>30000)]
    reason=np.select([(t[i]<s+200)|(t[i]>s+2000),end>t[-1],end-t[j]>2000,
                      bad[j+1]!=bad[i],gap[j]!=gap[i]],
                     ["entry","boundary","stale_exit","bad","gap"],default="valid")
    return pd.DataFrame({T:s,"prior":spread[k],"lag60":spread[np.where(lag<0,k,lag)],
                         "fallback":lag<0,"age":s-t[k],"reason":reason})


def inputs():
    z,y=ar.dataset()
    rows=[]
    for day in json.loads((prev.DATA/"config.json").read_text())["days"]:
        if not "2025-12-01"<=day<"2026-10-01":
            raise ValueError(day)
        start=d.stamp(day)
        s=y.loc[y.day==start//86400000,T].to_numpy()
        if not len(s):
            continue
        q=pl.read_parquet(diag.build.path_for(day),columns=["time_msc","bid","ask"]).sort("time_msc",maintain_order=True)
        t,b,a=[q[k].to_numpy() for k in q.columns]
        if not start<=t[0]<=t[-1]<start+86400000:
            raise ValueError(day)
        rows.append(audit(t,b,a,s))
    f=pd.concat(rows,ignore_index=True)
    if not np.array_equal(f[T],y[T]) or not np.array_equal(f.reason=="valid",y.end60>0):
        raise ValueError("grid or exclusions")
    f["frequency"]=z["tick_frequency_60"].to_numpy()
    f["session"]=y.session
    f["hour"]=pd.to_datetime(f[T],unit="ms",utc=True).dt.tz_convert(NY).dt.hour
    return f,y


def bounds(f):
    zero=f.Clock**2-f.Spread**2
    one=(1-f.Clock)**2-(1-f.Spread)**2
    loss=zero*(1-f.widen1)+one*f.widen1
    return [loss.fillna(op(zero,one)).mean() for op in (np.minimum,np.maximum)]


def report(f,out):
    g=f.dropna(subset=["widen1"]).copy()
    g["bc"]=(g.Clock-g.widen1)**2
    g["bs"]=(g.Spread-g.widen1)**2
    g["delta"]=g.bc-g.bs
    daily=g.groupby("day").agg(month=("month","first"),n=("delta","size"),total=("delta","sum"))
    save(out,"daily.csv",daily.reset_index())
    rows=[]
    cases=[("all",g),("dense",g[g.gap_ms<=2000])]
    cases.extend((f"omit_{m:02}",g[g.month!=m]) for m in sorted(g.month.unique()))
    for name,h in cases:
        cal=daily.month[daily.month.isin(h.month.unique())]
        agg=h.groupby("day").delta.agg(["sum","size"]).reindex(cal.index,fill_value=0)
        w=blocks(cal)
        den=w@agg["size"].to_numpy()
        ci=np.quantile((w@agg["sum"].to_numpy())[den>0]/den[den>0],[.025,.975])
        rows.append(dict(group=name,n=len(h),days=h.day.nunique(),clock=h.bc.mean(),spread=h.bs.mean(),
                         delta=h.delta.mean(),low=ci[0],high=ci[1]))
    save(out,"paired.csv",pd.DataFrame(rows))
    f["old"]=f.age>1000
    f["activity"]=pd.cut(f.frequency,[-np.inf,1,5,10,np.inf]).astype(str)
    f["decile"]=np.minimum(9,(10*f.Clock).astype(int))
    f=f.join(g[["bc","bs","delta"]])
    tables=[]
    for col in ["month","session","hour","old","activity","decile","reason"]:
        tab=f.groupby(col).agg(total=(T,"size"),n=("widen1","count"),days=("day","nunique"),
            forecast=("Clock","mean"),observed=("widen1","mean"),clock=("bc","mean"),
            spread=("bs","mean"),delta=("delta","mean"))
        tab["valid_forecast"]=f.Clock.where(f.widen1.notna()).groupby(f[col]).mean()
        tables.append(tab.assign(group=col,value=tab.index.astype(str)))
    save(out,"groups.csv",pd.concat(tables,ignore_index=True))


def main():
    start=time.monotonic()
    out=d.R/("robustness_v12d13_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    paths=[SOURCE/f"predictions_{m:02}.parquet" for m in range(3,10)]
    d.atomic(out/"config.json",dict(script=v.sha(Path(__file__)),plan=v.sha(PLAN),features=X,
        source=str(SOURCE),inputs={p.name:v.sha(p) for p in paths},threads=6,model="LogisticRegression max_iter=500 + Platt"))
    f,y=inputs()
    t=f[T].to_numpy()
    x=f[X].to_numpy()
    actual=y.widen1.to_numpy()
    parts=[]
    folds=[]
    for m,path in enumerate(paths,3):
        tr,ca=ar.edge.split(t,y.end60.to_numpy(),m)
        test=d.split(t,0,m)[2]
        h=f.loc[test].copy()
        orig=pl.read_parquet(path)
        if not np.array_equal(h[T],orig[T].to_numpy()) or not np.allclose(actual[test],orig["widen1"].to_numpy(),equal_nan=True):
            raise ValueError("D.12 mismatch")
        for col in ["Clock","day","month","widen1"]:
            h[col]=orig[col].to_numpy()
        model=d.LogisticRegression(max_iter=500).fit(x[tr],actual[tr])
        cal=d.LogisticRegression(max_iter=500).fit(logit(model.predict_proba(x[ca])[:,1]),actual[ca])
        h["Spread"]=transform(cal,model.predict_proba(x[test])[:,1])
        parts.append(h)
        folds.append(dict(month=m,train=int(tr.sum()),cal=int(ca.sum()),test=len(h)))
        print(m,flush=True)
    oos=pd.concat(parts,ignore_index=True)
    old=pl.read_parquet(ar.OLD/"paths.parquet").filter(pl.col("baseline")).sort(T)
    if not np.array_equal(old[T].to_numpy(),oos[T]) or not np.allclose(old["origin_spread"].to_numpy(),oos.prior):
        raise ValueError("spread mismatch")
    oos["gap_ms"]=old["gap_ms"].to_numpy()
    save(out,"folds.csv",pd.DataFrame(folds))
    save(out,"predictions.parquet",oos)
    report(oos,out)
    d.atomic(out/"complete.json",dict(seconds=time.monotonic()-start,bounds=bounds(oos),fallback=int(oos.fallback.sum())))


if __name__=="__main__":
    main()

