"""Local shock probability research. Run from repository root."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","POLARS_MAX_THREADS"):
    os.environ[key]="6"
import argparse, json, time, hashlib, uuid, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import polars as pl
from sklearn import metrics
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression
sys.path.insert(0,str(Path(__file__).resolve().parent))
import predictive_quality_core as core

R=Path("reports")
MARKET=R/"predictive_dataset_v124/market"
REG=R/"regime_2025-12-01_2026-10-01_20261212T065903245955/features"
TICKS=Path("data/raw/live/VantageMarkets-Live_4/NAS100.r/ticks")
T="available_ms"
P=[f"past_rv_{h}s" for h in core.H]
E=[f"ewma_rv_{h}s" for h in core.H]
G="velocity_5 velocity_60 acceleration_5 brownian_30 efficiency_60 tick_frequency_60 imbalance_60 spread shock_frequency_900 recovery_60 body_ratio_60 ema_60_20_distance atr_60".split()
C="seconds_to_next_event seconds_since_last_event next_event_importance event_count_next_300s".split()
B="hist_n hist_post_rv_q50 hist_post_spread_max_q90".split()
A=P+E+["hour"]
F=A+G
GROUPS=dict(LogPast=P,LogTechnical=F,Past=P,EWMA=E,Temporal=A,Technical=F,Calendar=F+C,History=F+C+B)

def stamp(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()*1000)

def join(m,g):
    t=m[T].to_numpy()
    if np.any((t<10**12)|(t%1000!=0)) or np.any(np.diff(t)<=0) or g[T].n_unique()!=len(g):
        raise ValueError("invalid signal grid")
    z=m.join_asof(g.rename({T:"source_ms"}),left_on=T,right_on="source_ms",strategy="backward",tolerance=0)
    if z.filter(pl.col("source_ms")>pl.col(T)).height:
        raise ValueError("future feature")
    return z

def day(f):
    d=f.stem
    if not "2025-12-01"<=d<"2026-10-01":
        raise ValueError(d)
    y,m,k=d.split("-")
    q=pl.read_parquet(TICKS/f"year={y}/month={m}/day={k}.parquet",columns=["time_msc","bid","ask"]).sort("time_msc",maintain_order=True)
    grid,flags,seg=core.dense_shocks(*(q[c].to_numpy() for c in q.columns))
    events=grid[flags.astype(bool)]
    g=pl.read_parquet(REG/f.name,columns=[T,"shock_start"]+G).sort(T)
    old=g.filter(pl.col("shock_start")==1)[T].to_numpy()
    labels=[f"shock_{h}s" for h in core.H]
    z=join(pl.read_parquet(f,columns=[T]+P+E+C+B+labels).sort(T),g)
    t=z[T].to_numpy()
    if np.any((t<stamp(d))|(t>=stamp(d)+86400000)):
        raise ValueError(d)
    audit=dict(date=d,n=len(t),dense=len(events),legacy=len(old),dense_only=len(np.setdiff1d(events,old)),legacy_only=len(np.setdiff1d(old,events)))
    l=grid.searchsorted(t,"right")
    audit["legacy_only_ms"]=np.setdiff1d(old,events).tolist()
    prev=np.zeros(len(t))
    for h,c in zip(core.H,labels):
        r=grid.searchsorted(t+h*1000,"right")
        valid=r-l==h
        if len(grid):
            valid &= seg[l.clip(max=len(seg)-1)]==seg[(r-1).clip(min=0)]
        truth=np.where(valid,events.searchsorted(t+h*1000,"right")>events.searchsorted(t,"right"),np.nan)
        a=z[c].cast(pl.Float64).to_numpy()
        audit[c]=dict(missing=int(np.isnan(a).sum()),different=int((~np.isclose(a,truth,equal_nan=True)).sum()),nested=int((a<prev).sum()))
        prev=np.fmax(prev,a)
        z=z.with_columns(pl.Series(c,truth))
    return z.with_columns(((pl.col(T)//3600000)%24).alias("hour")),events,audit

def split(t,h,month):
    a,b,c=[stamp(f"2026-{i:02}-01") for i in range(month-1,month+2)]
    end=t+h*1000
    return end<a,(t>=a)&(end<b),(t>=b)&(end<c)

def models(x,y,v):
    base=y.mean()
    yield "Historical",np.full(len(v),base)
    for name,col in [("Session","hour"),("Volatility","past_rv_60s")]:
        edges=np.arange(1,24) if col=="hour" else np.nanquantile(x[col].to_numpy(),np.arange(1,10)/10)
        i,j=[np.searchsorted(edges,u[col].to_numpy()) for u in (x,v)]
        yield name,((np.bincount(i,y,minlength=len(edges)+1)+20*base)/(np.bincount(i,minlength=len(edges)+1)+20))[j]
    pool=[]
    for name,cols in GROUPS.items():
        clf=(make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),LogisticRegression(max_iter=500))
             if name.startswith("Log") else HistGradientBoostingClassifier(max_iter=40,max_leaf_nodes=15,min_samples_leaf=100,early_stopping=False,random_state=42))
        p=np.full(len(v),base) if base in (0,1) else clf.fit(x.select(cols).to_numpy(),y).predict_proba(v.select(cols).to_numpy())[:,1]
        if name in ("Technical","LogTechnical","Temporal"):
            pool.append(p)
        yield name,p
    yield "Ensemble",np.mean(pool,axis=0)

def calibrate(y,p):
    yield "raw",p
    if min(y.sum(),len(y)-y.sum())<20:
        return
    logit=np.log(np.clip(p,1e-8,1)/np.clip(1-p,1e-8,1))[:,None]
    yield "platt",LogisticRegression().fit(logit[:len(y)],y).predict_proba(logit)[:,1]
    yield "isotonic",IsotonicRegression(out_of_bounds="clip").fit(p[:len(y)],y).predict(p)

def project(p):
    # Least squares isotonic regression via the max-min formula.
    sums=np.column_stack([np.zeros(len(p)),p.cumsum(axis=1)])
    out=np.empty_like(p,dtype=float)
    for i in range(p.shape[1]):
        out[:,i]=np.maximum.reduce([
            np.minimum.reduce([(sums[:,b]-sums[:,a])/(b-a)
                               for b in range(i+1,p.shape[1]+1)])
            for a in range(i+1)])
    # Subtracting cumulative sums can move exact endpoints by a few ulps.
    if not np.isfinite(out).all() or out.min() < -1e-12 or out.max() > 1+1e-12:
        raise ValueError("invalid projected probabilities")
    return np.maximum.accumulate(np.clip(out,0.,1.),axis=1)

def atomic(path,data):
    tmp=path.with_suffix(".tmp")
    if path.suffix==".json":
        tmp.write_text(json.dumps(data,indent=2))
    elif path.suffix==".csv":
        data.write_csv(tmp)
    else:
        data.write_parquet(tmp)
    tmp.replace(path)


def episodes(t,alerts,events,h):
    def covered(s):
        j=s.searchsorted(events,"left")-1
        return (j>=0)&(events-s[j]<=h*1000) if len(s) else np.zeros(len(events),bool)
    s=t[alerts]
    hits=covered(s)
    groups=np.split(s,np.where(np.diff(s)>10000)[0]+1) if len(s) else []
    rows=[]
    leads=[]
    for group in groups:
        j=events.searchsorted(group,"right")
        nxt=np.r_[events,np.iinfo(np.int64).max][j]
        ok=nxt<=group+h*1000
        rows.append(dict(start=int(group[0]),end=int(group[-1]),duration_s=float((group[-1]-group[0])/1000),hit=bool(ok.any())))
    if hits.any():
        leads=(events[hits]-s[s.searchsorted(events[hits]-h*1000)])/1000
    eligible=covered(t).sum()
    false=sum(not r["hit"] for r in rows)
    hours=np.minimum(np.diff(t),10000).sum()/3600000
    return rows,dict(events=len(events),eligible=int(eligible),caught=int(hits.sum()),
        recall=hits.mean() if len(events) else None,eligible_recall=hits.sum()/eligible if eligible else None,
        precision=1-false/len(rows) if rows else None,false=false,hours=hours,false_per_hour=false/hours if hours else None,
        **{f"lead{q}":np.percentile(leads,q) if len(leads) else None for q in (10,50,90)})

def score(y,p,a,base):
    pos=y.sum()
    loss=(p-y)**2
    ref=((base-y)**2).mean()
    bins=np.minimum((p*10).astype(int),9)
    curve=[]
    for i in np.unique(bins):
        mask=bins==i
        curve.append(dict(bin=i,n=mask.sum(),forecast=p[mask].mean(),rate=y[mask].mean()))
    prec=y[a].mean() if a.any() else np.nan
    return dict(n=len(y),positive=pos,rate=y.mean(),brier=loss.mean(),skill=1-loss.mean()/ref if ref else None,
        logloss=metrics.log_loss(y,p,labels=[0,1]),ap=metrics.average_precision_score(y,p) if pos else None,
        auc=metrics.roc_auc_score(y,p) if 0<pos<len(y) else None,
        ece=sum(r["n"]*abs(r["forecast"]-r["rate"]) for r in curve)/len(y),
        alerts=a.sum(),precision=prec,recall=y[a].sum()/pos if pos else None,lift=prec/y.mean() if pos else None),curve

def subsets(v):
    d=np.abs(v["velocity_60"].to_numpy()*60)
    n,s=[v[c].cast(pl.Float64).to_numpy() for c in C[:2]]
    zone=np.select([s<=60,n<=60,n<=900,s<=300,s<=900],["release","imminent","pre","post","recovery"],default="normal")
    return {"all":np.ones(len(v),bool),"early":d<40,"strong":d<25,"ongoing":d>=75,
            **{k:zone==k for k in np.unique(zone)}}

def bootstrap(rows):
    """Paired UTC-day resampling, observation-weighted Brier differences."""
    groups={}
    for row in rows:
        key=tuple(row[k] for k in ("model","variant","h","subset"))
        groups.setdefault(key,[]).append(row)
    result=[]
    for (model,variant,h,subset),values in groups.items():
        n=np.array([r["n"] for r in values])
        rng=np.random.default_rng(42)
        draw=rng.integers(len(n),size=(1000,len(n)))
        for baseline in ("Historical_raw","Session_raw","Volatility_raw"):
            ref=groups[baseline,"original",h,subset]
            delta=np.array([a["brier"]-b["brier"] for a,b in zip(values,ref)])
            means=(delta*n)[draw].sum(axis=1)/n[draw].sum(axis=1)
            result.append(dict(model=model,variant=variant,h=h,subset=subset,baseline=baseline,
                days=len(n),delta=np.average(delta,weights=n),
                low=np.quantile(means,.025) if len(n)>1 else None,
                high=np.quantile(means,.975) if len(n)>1 else None))
    return result

def fold(z,events,month,hs,out):
    start=time.monotonic()
    t=z[T].to_numpy()
    cal,test=split(t,0,month)[1:]
    v=z.filter(cal|test)
    u=v[T].to_numpy()
    nc=cal.sum()
    events=events[(events>=stamp(f"2026-{month:02}-01"))&(events<stamp(f"2026-{month+1:02}-01"))]
    tables={k:[] for k in ("metrics","daily_errors","calibration","alert_episodes","event_metrics","folds","consistency")}
    preds={}
    labels={}
    for h in hs:
        print(month,h,"fit",flush=True)
        y=z[f"shock_{h}s"].to_numpy()
        train,valid,hold=[m&np.isfinite(y) for m in split(t,h,month)]
        if not all(m.any() for m in (train,valid,hold)):
            raise ValueError("empty split")
        labels[h]=np.where((valid|hold)[cal|test],y[cal|test],np.nan)
        idx=np.flatnonzero(valid[cal|test])
        order=np.r_[idx,np.setdiff1d(np.arange(len(v)),idx)]
        inv=np.argsort(order)
        tables["folds"].append(dict(month=month,h=h,train=train.sum(),train_pos=y[train].sum(),cal=len(idx),cal_pos=y[valid].sum(),test=hold.sum()))
        for name,p in models(z.filter(train),y[train],v):
            for method,b in calibrate(y[valid],p[order]):
                preds.setdefault(name+"_"+method,{})[h]=b[inv]
    masks=subsets(v)
    corrected={}
    for name,by_h in preds.items():
        matrix=np.column_stack(list(by_h.values()))
        variants={"original":matrix}
        if len(by_h)==len(hs)>1:
            variants["projected"]=corrected[name]=project(matrix)
            tables["consistency"].append(dict(model=name,n=len(u)-nc,violations=(np.diff(matrix[nc:],axis=1)<0).any(axis=1).sum()))
        for variant,mat in variants.items():
            for j,h in enumerate(by_h):
                p=mat[:,j]
                yy=labels[h]
                base=preds["Historical_raw"][h][0]
                key=dict(model=name,variant=variant,h=h)
                ix=np.isfinite(yy)&(np.arange(len(u))>=nc)
                for subset,mask in masks.items():
                    testmask=mask&ix
                    if not testmask.any():
                        continue
                    ca=p[:nc][mask[:nc]&np.isfinite(yy[:nc])]
                    y,b,s=yy[testmask],p[testmask],u[testmask]
                    k=dict(**key,subset=subset)
                    thresholds=np.quantile(ca,[.99,.95],method="higher") if len(ca) else [np.inf]*2
                    alerts=b>thresholds[0]
                    result,curve=score(y,b,alerts,base)
                    tables["metrics"].append(dict(**k,**result,threshold=thresholds[0],precision5=y[b>thresholds[1]].mean() if (b>thresholds[1]).any() else None))
                    tables["calibration"].extend(dict(**k,**r) for r in curve)
                    if subset in ("all","early","strong"):
                        rows,summary=episodes(s,alerts,events,h)
                        tables["alert_episodes"].extend(dict(**k,**r) for r in rows)
                        tables["event_metrics"].append(dict(**k,**summary))
                        days=s//86400000
                        for day_id in np.unique(days):
                            m=days==day_id
                            tables["daily_errors"].append(dict(**k,day=day_id,n=m.sum(),brier=((y[m]-b[m])**2).mean(),bias=(b[m]-y[m]).mean()))
    for h in hs:
        frame={T:u[nc:],"label_end_ms":u[nc:]+h*1000,"label":labels[h][nc:]}
        for name,by_h in preds.items():
            if h in by_h:
                frame[name]=by_h[h][nc:]
                if len(by_h)==len(hs)>1:
                    frame[name+"_projected"]=corrected[name][nc:,hs.index(h)]
        atomic(out/f"predictions_{h}.parquet",pl.DataFrame(frame))
    tables["uncertainty"]=bootstrap(tables["daily_errors"])
    for name,rows in tables.items():
        atomic(out/(name+(".parquet" if name=="alert_episodes" else ".csv")),pl.DataFrame(rows,infer_schema_length=None))
    atomic(out/"done.json",dict(seconds=time.monotonic()-start))

def checkpoint(root,cfg,resume):
    if resume:
        if json.loads((root/"config.json").read_text())!=cfg:
            raise ValueError("incompatible resume")
    else:
        root.mkdir()
        atomic(root/"config.json",cfg)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--resume")
    args=parser.parse_args()
    months=list(range(3,10)) if args.full else [3]
    hs=list(core.H) if args.full else [60]
    files=sorted(f for f in MARKET.glob("*.parquet") if "2025-12-01"<=f.stem<f"2026-{months[-1]+1:02}-01")
    sources=[]
    for f in files:
        y,m,d=f.stem.split("-")
        for path in (f,REG/f.name,TICKS/f"year={y}/month={m}/day={d}.parquet"):
            info=path.stat()
            sources.append([str(path),info.st_size,info.st_mtime_ns])
    import sklearn
    cfg=dict(inputs=sources,versions=[sklearn.__version__,np.__version__,pl.__version__],
             hgb=dict(max_iter=40,max_leaf_nodes=15,min_samples_leaf=100,early_stopping=False),
             logistic_max_iter=500,months=months,horizons=hs,seed=42,threads=6,groups=GROUPS,market=str(MARKET),regime=str(REG),ticks=str(TICKS),
             days=[f.stem for f in files],code=hashlib.sha256(Path(__file__).read_bytes()+Path(core.__file__).read_bytes()).hexdigest())
    root=Path(args.resume) if args.resume else R/("shock_v12d1_"+uuid.uuid4().hex)
    print(root,flush=True)
    checkpoint(root,cfg,args.resume)
    atomic(root/"feature_manifest.json",GROUPS)
    frames,events,audit=zip(*(day(f) for f in files))
    z=pl.concat(frames,how="vertical_relaxed")
    atomic(root/"audit.json",dict(days=audit,missing={c:int((~np.isfinite(z[c].to_numpy())).sum()) for c in F+C+B}))
    for month in months:
        out=root/f"2026-{month:02}"
        out.mkdir(exist_ok=True)
        if not (out/"done.json").exists() or not all((out/f"predictions_{h}.parquet").exists() for h in hs):
            fold(z,np.concatenate(events),month,hs,out)
    atomic(root/"complete.json",dict(months=months))

if __name__=="__main__":
    main()
