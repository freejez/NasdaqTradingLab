"""D.16 monotone adaptive logistic recalibration, offline only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from liquidity_stress import d,v,T,pl,np,pd,time,uuid,save,blocks,H,W,outage,logit,expit,json
from scipy.optimize import minimize

SOURCE=d.R/"stress_v12d15_216327b9a8e744878c0142dedd9e77fa"
PLAN=Path("docs/plans/V1.2D.16_SLOPE.md")


def fit(x,y):
    if len(y)<100:
        return 0.,1.
    def objective(theta):
        b,a=theta
        z=b+a*x
        residual=expit(z)-y
        loss=(np.logaddexp(0,z)-y*z).sum()+5*b*b+25*(a-1)**2
        return loss,np.array([residual.sum()+10*b,residual@x+50*(a-1)])
    res=minimize(objective,[0.,1.],jac=True,method="L-BFGS-B",bounds=[(None,None),(0,None)])
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def replay(f):
    t=f[T].to_numpy()
    end=f.end60.to_numpy()
    y=f.widen1.to_numpy()
    p=f.Clock.to_numpy()
    ok=np.isfinite(y)
    if np.any(np.diff(t)<=0) or not np.array_equal(ok,end>t) or not np.isin(y[ok],[0,1]).all():
        raise ValueError("timeline")
    if not ((p>0)&(p<1)).all():
        raise ValueError("probabilities")
    lost,discard,recovery=outage(t,end)
    x=logit(p)
    normal,feed=p.copy(),p.copy()
    rows=[]
    for m,g in f.groupby("month"):
        if m not in range(3,10):
            raise ValueError("month")
        start=d.stamp(f"2026-{m:02}-01")
        if g[T].min()<start or g[T].max()>=d.stamp(f"2026-{m+1:02}-01"):
            raise ValueError("dates")
        for cut in np.unique(g[T].to_numpy()//H*H):
            l,i,j=t.searchsorted([max(start,cut-W),cut,cut+H])
            ix=l+np.flatnonzero(ok[l:i]&(end[l:i]<cut))
            b,a=fit(x[ix],y[ix])
            if len(ix)>=100:
                normal[i:j]=expit(b+a*x[i:j])
            keep=ix[~discard[ix]]
            fb,fa=(b,a) if len(keep)==len(ix) else fit(x[keep],y[keep])
            if len(keep)>=100:
                feed[i:j]=expit(fb+fa*x[i:j])
            rows.append(dict(cut=int(cut),n=len(ix),last_end=int(end[ix].max()) if len(ix) else -1,
                             b=b,a=a,feed_n=len(keep),feed_b=fb,feed_a=fa))
        print(m,flush=True)
    feed[lost]=np.nan
    return f.assign(Slope=normal,SlopeFeed=feed,recovery=recovery),pd.DataFrame(rows)


def interval(delta,day,cal,w):
    tab=delta.groupby(day).agg(["sum","size"]).reindex(cal.index,fill_value=0)
    den=w@tab["size"].to_numpy()
    valid=den>0
    lo,hi=np.quantile((w@tab["sum"].to_numpy())[valid]/den[valid],[.025,.975])
    return dict(n=len(delta),days=day.nunique(),delta=delta.mean(),low=lo,high=hi,draws=int(valid.sum())),tab


def report(f,out):
    frame=f.dropna(subset=["widen1"])
    pairs=[]
    bands=[]
    daily=[]
    for scope,g in [("all",frame),("noJune",frame[frame.month!=6])]:
        cal=g.groupby("day").month.first()
        w=blocks(cal)
        for group,h in [("high",g[g.Nominal>=.8]),("low",g[g.Nominal<.2]),("overall",g),
                        ("cold",g[g.cold]),("first24",g[g.first24]),("recovery",g[g.recovery]),
                        ("feed",g[g.Feed.notna()])]:
            u,r=("SlopeFeed","Feed") if group in ("recovery","feed") else ("Slope","Nominal")
            if h.empty:
                continue
            if h[[u,r]].isna().any().any():
                raise ValueError("support")
            a=(h[u]-h.widen1)**2
            b=(h[r]-h.widen1)**2
            stats,tab=interval(a-b,h.day,cal,w)
            pairs.append(dict(scope=scope,group=group,brier=a.mean(),baseline=b.mean(),
                              forecast=h[u].mean(),original=h[r].mean(),rate=h.widen1.mean(),**stats))
            daily.append(tab.reset_index().assign(scope=scope,group=group))
        for model in ["Nominal","Slope"]:
            high=g[g[model]>=.8]
            for label,h in [("80+",high),("80-90",high[high[model]<.9]),("90+",high[high[model]>=.9])]:
                parts=[("all",-1,h)]
                if scope=="all":
                    for key in ["month","session"]:
                        parts.extend((key,k,z) for k,z in h.groupby(key))
                for key,k,z in parts:
                    if z.empty:
                        continue
                    stats,_=interval(z[model]-z.widen1,z.day,cal,w)
                    bands.append(dict(scope=scope,model=model,band=label,group=key,value=k,
                                      forecast=z[model].mean(),rate=z.widen1.mean(),**stats))
    save(out,"daily.csv",pd.concat(daily,ignore_index=True))
    save(out,"paired.csv",pd.DataFrame(pairs))
    save(out,"bands.csv",pd.DataFrame(bands))


def main():
    start=time.monotonic()
    path=SOURCE/"predictions.parquet"
    sha=v.sha(path)
    if sha!=json.loads((SOURCE/"complete.json").read_text())["sha"]:
        raise ValueError("archive")
    out=d.R/("slope_v12d16_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    d.atomic(out/"config.json",dict(source=str(path),sha=sha,script=v.sha(Path(__file__)),plan=v.sha(PLAN),
        features=["Clock"],penalties=[5,25],minimum=100,hours=120,seed=42,threads=6,months=list(range(3,10))))
    f=pd.DataFrame(pl.read_parquet(path).to_dict(as_series=False))
    pred,hist=replay(f)
    if not np.array_equal(pred.Feed.isna(),pred.SlopeFeed.isna()):
        raise ValueError("outage")
    save(out,"hourly.csv",hist)
    save(out,"predictions.parquet",pred)
    report(pred,out)
    d.atomic(out/"complete.json",dict(seconds=time.monotonic()-start,rows=len(pred),sha=v.sha(out/"predictions.parquet")))


if __name__=="__main__":
    main()
