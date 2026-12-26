"""D.15 deterministic offline stress replay on the archived D.14 grid."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from liquidity_drift import d,v,T,pl,np,pd,time,uuid,save,blocks,H,W,offset,logit,expit

SOURCE=d.R/"drift_v12d14_a85a13d44ccb4248ad587bee7744254d"
PLAN=Path("docs/plans/V1.2D.15_STRESS.md")
DELAYS=[5,60,360,1440]
DAY=24*H


def outage(t,end):
    midnight=t//DAY*DAY
    wed=(t//DAY+3)%7==2
    start=midnight+13*H
    resume=midnight+16*H+H//4
    lost=wed&(t>=start)&(t<resume)
    return lost,lost|(wed&(t<start)&(end>=start)),wed&(t>=resume)&(t<midnight+19*H)


def replay(f):
    t=f[T].to_numpy()
    end=f.end60.to_numpy()
    y=f.widen1.to_numpy()
    ok=np.isfinite(y)
    if np.any(np.diff(t)<=0) or not np.array_equal(ok,end>t) or not np.isin(y[ok],[0,1]).all():
        raise ValueError("timeline")
    p=f.Clock.to_numpy()
    if not ((p>0)&(p<1)).all():
        raise ValueError("probabilities")
    x=logit(p)
    lost,discard,recovery=outage(t,end)
    names=["Nominal","Hold","Feed","Continuous","Reset"]+[f"delay{i}" for i in DELAYS]
    scores={name:np.full(len(t),np.nan) for name in names}
    counts=np.zeros(len(t),int)
    for m,g in f.groupby("month"):
        if m not in range(3,10):
            raise ValueError("month")
        start=d.stamp(f"2026-{m:02}-01")
        if g[T].min()<start or g[T].max()>=d.stamp(f"2026-{m+1:02}-01"):
            raise ValueError("dates")
        held=0.
        for cut in np.unique(g[T].to_numpy()//H*H):
            l,i,j=t.searchsorted([cut-W,cut,cut+H])
            ix=l+np.flatnonzero(ok[l:i]&(end[l:i]<cut))
            if len(ix)>=100:
                scores["Continuous"][i:j]=y[ix].mean()
            ix=ix[t[ix]>=start]
            counts[i:j]=len(ix)
            if len(ix)>=100:
                scores["Reset"][i:j]=y[ix].mean()
            def apply(name,b):
                scores[name][i:j]=expit(x[i:j]+b) if b else p[i:j]
            shift=offset(x[ix],y[ix])
            apply("Nominal",shift)
            if not ((cut//DAY+3)%7<5 and 13<=cut//H%24<16):
                held=shift
            apply("Hold",held)
            keep=ix[~discard[ix]]
            apply("Feed",offset(x[keep],y[keep]))
            for delay in DELAYS:
                keep=ix[end[ix]<cut-delay*60000]
                apply(f"delay{delay}",offset(x[keep],y[keep]))
    scores["Feed"][lost]=np.nan
    return f.assign(**scores,cold=counts<100,recovery=recovery,
                    first24=f[T]<f.groupby("month")[T].transform("min")+DAY)


def report(pred,out):
    f=pred.dropna(subset=["widen1"]).copy()
    f["band"]=np.minimum(9,(10*f.Nominal).astype(int))
    tabs=[]
    for keys in [["band"],["session"],["session","band"],["month"],["cold"],["first24"]]:
        tab=f.groupby(keys).agg(n=(T,"size"),days=("day","nunique"),forecast=("Nominal","mean"),
                                rate=("widen1","mean")).reset_index()
        tab["group"]="_".join(keys)
        tabs.append(tab)
    save(out,"reliability.csv",pd.concat(tabs,ignore_index=True).fillna(-1))
    rows=[]
    days=[]
    for scope,g in [("all",f),("noJune",f[f.month!=6])]:
        cal=g.groupby("day").month.first()
        w=blocks(cal)
        cases=[("primary","Nominal","Continuous",g),("matched","Nominal","Reset",g),
               ("cold","Nominal","Continuous",g[g.cold]),("first24","Nominal","Continuous",g[g.first24]),
               ("recovery","Feed","Nominal",g[g.recovery])]
        cases.extend(("stress",k,"Nominal",g) for k in ["Hold","Feed"]+[f"delay{i}" for i in DELAYS])
        for group,a,b,h in cases:
            u=h.dropna(subset=[a,b])
            if u.empty:
                continue
            la=(u[a]-u.widen1)**2
            lb=(u[b]-u.widen1)**2
            tab=(la-lb).groupby(u.day).agg(["sum","size"]).reindex(cal.index,fill_value=0)
            den=w@tab["size"].to_numpy()
            valid=den>0
            lo,hi=np.quantile((w@tab["sum"].to_numpy())[valid]/den[valid],[.025,.975])
            rows.append(dict(scope=scope,group=group,model=a,ref=b,eligible=len(h),n=len(u),
                days=u.day.nunique(),brier=la.mean(),baseline=lb.mean(),delta=la.mean()-lb.mean(),low=lo,high=hi))
            days.append(tab.reset_index().assign(scope=scope,group=group,model=a,ref=b))
    save(out,"paired.csv",pd.DataFrame(rows))
    save(out,"daily.csv",pd.concat(days,ignore_index=True))


def main():
    start=time.monotonic()
    path=SOURCE/"predictions.parquet"
    sha=v.sha(path)
    if sha!=json.loads((SOURCE/"complete.json").read_text())["sha"]:
        raise ValueError("archive")
    out=d.R/("stress_v12d15_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    d.atomic(out/"config.json",dict(source=str(path),sha=sha,plan=v.sha(PLAN),script=v.sha(Path(__file__)),
        delays_minutes=DELAYS,features=["Clock"],history=["end60","widen1"],threads=6,seed=42,window_hours=120,
        months=list(range(3,10)),minimum=100,penalty=5))
    cols=[T,"day","month","session","end60","widen1","Clock","RollingClock"]
    f=pd.DataFrame(pl.read_parquet(path,columns=cols).to_dict(as_series=False))
    pred=replay(f)
    if not np.array_equal(pred.Nominal,pred.RollingClock):
        raise ValueError("D.14 mismatch")
    save(out,"predictions.parquet",pred)
    report(pred,out)
    d.atomic(out/"complete.json",dict(seconds=time.monotonic()-start,rows=len(pred),
        missing_feed=int(pred.Feed.isna().sum()),sha=v.sha(out/"predictions.parquet")))


if __name__=="__main__":
    main()
