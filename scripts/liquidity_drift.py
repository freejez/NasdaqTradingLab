"""D.14 hourly replay of matured-label calibration."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from liquidity_robustness import ar,d,v,T,pl,np,pd,time,uuid,save,blocks
from scipy.special import expit,logit
from scipy.optimize import brentq

SOURCE=d.R/"robustness_v12d13_4332f43914b24168b13b21e84a4a3c37"/"predictions.parquet"
PLAN=Path("docs/plans/V1.2D.14_DRIFT.md")
H=3600000
W=120*H
BASE=["Clock","Spread"]
MODELS=BASE+["RollingClock","RollingSpread"]


def offset(x,y):
    if len(y)<100:
        return 0.
    return brentq(lambda b: expit(x+b).sum()-y.sum()+10*b,-40,40)


def replay(f):
    t=f[T].to_numpy()
    end=f.end60.to_numpy()
    y=f.widen1.to_numpy()
    ok=np.isfinite(y)
    if (np.diff(t)<=0).any() or not np.array_equal(ok,end>t) or not np.isin(y[ok],[0,1]).all():
        raise ValueError("invalid timeline")
    p=f[BASE].to_numpy()
    if not ((p>0)&(p<1)).all():
        raise ValueError("invalid probabilities")
    x=logit(p)
    result=p.copy()
    stats=f[["prior","frequency","rv"]].to_numpy()
    history=[]
    for month,g in f.groupby("month"):
        start=d.stamp(f"2026-{month:02}-01")
        if g[T].min()<start or g[T].max()>=d.stamp(f"2026-{month+1:02}-01"):
            raise ValueError("month")
        for cut in np.unique(g[T].to_numpy()//H*H):
            a,b,c,e=t.searchsorted([max(start,cut-2*W),max(start,cut-W),cut,cut+H])
            def matured(i,j,limit):
                return np.flatnonzero(ok[i:j] & (end[i:j]<limit))+i
            ix=matured(b,c,cut)
            old=matured(a,b,cut-W)
            row=dict(cut_ms=int(cut),n=len(ix),previous=len(old),last_end=int(end[ix].max()) if len(ix) else -1)
            for k,name in enumerate(BASE):
                shift=offset(x[ix,k],y[ix])
                row[name]=shift
                if shift:
                    result[c:e,k]=expit(x[c:e,k]+shift)
            if len(ix):
                row["residual"]=(y[ix]-p[ix,0]).mean()
            if min(len(ix),len(old))>=100:
                row["residual_change"]=row["residual"]-(y[old]-p[old,0]).mean()
                for key,val in zip(["spread_change","frequency_change","rv_change"],
                                   stats[ix].mean(axis=0)-stats[old].mean(axis=0)):
                    row[key]=val
            history.append(row)
    return f.assign(RollingClock=result[:,0],RollingSpread=result[:,1]),pd.DataFrame(history)


def report(f,out):
    g=f.dropna(subset=["widen1"]).copy()
    for name in MODELS:
        g["loss_"+name]=(g[name]-g.widen1)**2
    g["activity"]=pd.cut(g.frequency,[-np.inf,1,5,10,np.inf]).astype(str)
    g["context"]=np.where(g.zone=="normal","normal","near")
    tables=[]
    for key in ["month","session","activity","context","zone"]:
        for scope,u in [("all",g),("noJune",g[g.month!=6])]:
            for val,h in u.groupby(key):
                row=dict(scope=scope,group=key,value=str(val),n=len(h),days=h.day.nunique(),rate=h.widen1.mean())
                for m in MODELS:
                    row[m]=h["loss_"+m].mean()
                    row["mean_"+m]=h[m].mean()
                tables.append(row)
    save(out,"groups.csv",pd.DataFrame(tables))
    daily=g.groupby("day").agg(month=("month","first"),n=(T,"size"),
        **{m:("loss_"+m,"sum") for m in MODELS})
    save(out,"daily.csv",daily.reset_index())
    rows=[]
    for scope,h in [("all",daily),("noJune",daily[daily.month!=6])]:
        w=blocks(h.month)
        den=w@h.n.to_numpy()
        for ref in ["Clock","Spread","RollingSpread"]:
            diff=h.RollingClock-h[ref]
            lo,hi=np.quantile((w@diff.to_numpy())/den,[.025,.975])
            rows.append(dict(scope=scope,reference=ref,n=h.n.sum(),days=len(h),rolling=h.RollingClock.sum()/h.n.sum(),
                baseline=h[ref].sum()/h.n.sum(),delta=diff.sum()/h.n.sum(),low=lo,high=hi))
    save(out,"paired.csv",pd.DataFrame(rows))
    rows=[]
    for month,h in f.groupby("month"):
        row=dict(month=month,total=len(h),missing=h.widen1.isna().sum(),near=(h.zone!="normal").mean())
        for key in ["prior","frequency","rv","age"]:
            for q in [10,50,90]:
                row[key+str(q)]=h[key].quantile(q/100)
        rows.append(row)
    save(out,"regimes.csv",pd.DataFrame(rows))


def main():
    start=time.monotonic()
    out=d.R/("drift_v12d14_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    d.atomic(out/"config.json",dict(source=str(SOURCE),sha=v.sha(SOURCE),plan=v.sha(PLAN),
        script=v.sha(Path(__file__)),features=BASE,window_hours=120,minimum=100,penalty=5,
        threads=6,bootstrap_seed=42,months=list(range(3,10))))
    f=pd.DataFrame(pl.read_parquet(SOURCE).to_dict(as_series=False))
    z,y=ar.dataset()
    mask=y[T]>=d.stamp("2026-03-01")
    if not np.array_equal(f[T],y.loc[mask,T]) or not np.allclose(f.widen1,y.loc[mask,"widen1"],equal_nan=True):
        raise ValueError("D.13 alignment")
    f["end60"]=y.loc[mask,"end60"].to_numpy()
    f["zone"]=y.loc[mask,"zone"].to_numpy()
    f["rv"]=z[ar.RV].to_numpy()[mask.to_numpy()]
    pred,hist=replay(f)
    save(out,"hourly.csv",hist)
    save(out,"predictions.parquet",pred)
    report(pred,out)
    d.atomic(out/"complete.json",dict(seconds=time.monotonic()-start,hours=len(hist),
        active=int((hist.n>=100).sum()),sha=v.sha(out/"predictions.parquet")))


if __name__=="__main__":
    main()
