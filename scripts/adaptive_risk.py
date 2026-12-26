"""D.11 fixed budget risk prediction. Historical research only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import risk_filter as rf
from risk_filter import d,v,T,pl,np,pd,json,time,uuid,prev,diag,save,spaced,edge
from summarize_risk_filter import outcomes
import argparse,sklearn

OLD=d.R/"risk_v12d10_cf5faba1247e4fac881767df4eb1f1ad"
PLAN=Path("docs/plans/V1.2D.11_ADAPTIVE_RISK.md")
TARGETS=["stop10","stop20","stop40","widen1"]
RV="past_rv_60s"
EW="ewma_rv_60s"
VOL=["log_rv","log_ew"]
CLOCK=VOL+["sin_ny","cos_ny"]+[f"session{i}" for i in range(4)]
LIQ=CLOCK+["spread","tick_frequency_60","imbalance_60"]
FULL=LIQ+prev.MOTION+["efficiency_60","brownian_30","shock_frequency_900","recovery_60"]
GROUPS={"RV60":["log_rv"],"EWMA":["log_ew"],"Vol":VOL,"Session":CLOCK,
        "Liquidity":LIQ,"Logistic":FULL,"HGB":FULL,"CalendarProxy":FULL+prev.b.CAL}
K=20


def quota(scores,reference,position):
    """Online decisions, reset at position zero, no knowledge of remaining day."""
    ref=np.sort(reference)
    if not len(ref) or not np.isfinite(ref).all() or not np.isfinite(scores).all():
        raise ValueError("invalid ranking data")
    rank=(ref.searchsorted(scores,"left")+ref.searchsorted(scores,"right"))/(2*len(ref))
    value=[0.]
    for _ in range(K-1):
        value.append(value[-1]+.5*(1-value[-1])**2)
    chosen=np.zeros(len(rank),bool)
    used=False
    for i,pos in enumerate(position):
        if pos==0:
            used=False
        if not used and rank[i]>=value[K-1-pos]:
            chosen[i]=True
            used=True
    return chosen


def dataset():
    paths=OLD/"paths.parquet"
    if v.sha(paths)!=json.loads((OLD/"complete.json").read_text())["sha"]:
        raise ValueError("D.10 checksum")
    file=prev.DATA/"features.parquet"
    if v.sha(file)!=json.loads((edge.old.SOURCE/"config.json").read_text())["inputs"][file.name]:
        raise ValueError("D.7 checksum")
    z=pl.read_parquet(file).filter(pl.col("risk40")&(pl.col("distance")<25))
    ts=z[T].to_numpy()
    if not d.stamp("2025-12-01")<=ts[0]<=ts[-1]<d.stamp("2026-10-01") or np.any(np.diff(ts)<=0):
        raise ValueError("period")
    z=z.filter(spaced(ts,np.ones(len(ts),bool),62))
    t=z[T].to_numpy()
    old=pl.read_parquet(paths).filter(pl.col("baseline")).sort(T)
    cols=[T,"end60","long_mae","short_mae","L60","S60","widen"]
    if not np.array_equal(old[T].to_numpy(),t[t>=d.stamp("2026-03-01")]):
        raise ValueError("D.10 grid")
    rows=[]
    for day in json.loads((prev.DATA/"config.json").read_text())["days"]:
        path=diag.build.path_for(day)
        if day>="2026-03-01":
            continue
        start=d.stamp(day)
        s=t[(t>=start)&(t<start+86400000)]
        q=pl.read_parquet(path,columns=["time_msc","bid","ask"]).sort("time_msc",maintain_order=True)
        args=[q[k].to_numpy() for k in q.columns]
        if not start<=args[0][0]<=args[0][-1]<start+86400000:
            raise ValueError(day)
        rows.append(rf.path_stats(*args,s)[cols])
    rows.append(pd.DataFrame(old.select(cols).to_dict(as_series=False)))
    y=pd.concat(rows,ignore_index=True)
    if not np.array_equal(t,y[T]):
        raise ValueError("path alignment")
    y["Momentum"]=np.where(z["velocity_5"].to_numpy()>=0,1,-1)
    if not np.array_equal(y.Momentum.to_numpy()[-len(old):],old["Momentum"].to_numpy()):
        raise ValueError("momentum")
    y=outcomes(y)
    y.loc[y.end60<0,TARGETS]=np.nan
    ny=pd.to_datetime(t,unit="ms",utc=True).tz_convert("America/New_York")
    phase=2*np.pi*(ny.hour*60+ny.minute)/1440
    z=z.with_columns(pl.Series("sin_ny",np.sin(phase)),pl.Series("cos_ny",np.cos(phase)),
        *[(pl.col("session")==i).cast(pl.Int8).alias(f"session{i}") for i in range(4)],
        pl.col(RV).log1p().alias("log_rv"),pl.col(EW).log1p().alias("log_ew"))
    y["day"]=t//86400000
    y["pos"]=y.groupby("day").cumcount()%K
    y["block"]=y.day*10000+y.groupby("day").cumcount()//K
    y["zone"]=prev.zone(z)
    y["session"]=z["session"].to_numpy()
    return z,y


def calibrate(values,truth):
    if min(truth.sum(),len(truth)-truth.sum())<20:
        return values,"raw"
    odds=np.log(np.clip(values,1e-8,1)/np.clip(1-values,1e-8,1))[:,None]
    model=d.LogisticRegression(max_iter=500).fit(odds[:len(truth)],truth)
    return model.predict_proba(odds)[:,1],"platt"


def fold(z,y,m,out):
    t=z[T].to_numpy()
    end=y.end60.to_numpy()
    tr,ca=edge.split(t,end,m)
    start,stop=[d.stamp(f"2026-{i:02}-01") for i in (m,m+1)]
    test=(t>=start)&(t<stop)
    use=ca|test
    frame=y.loc[test].copy()
    frame.loc[frame.end60>=stop,TARGETS+["net"]]=np.nan
    frame["month"]=m
    rv=z[RV].to_numpy()
    lo,hi=np.nanquantile(rv[tr],[.33,.67])
    frame["regime"]=np.select([~np.isfinite(rv[test]),rv[test]<=lo,rv[test]<=hi],
                              ["missing","low","medium"],default="high")
    position=frame.pos.to_numpy()
    nc=int(ca.sum())
    rng=np.random.default_rng(42+m)
    random=rng.integers(K,size=frame.block.nunique())
    frame["Random"]=random[pd.factorize(frame.block)[0]]==position
    logs=[]
    extra={}
    for target in TARGETS:
        truth=y[target].to_numpy()
        if not np.isfinite(truth[tr|ca]).all() or np.unique(truth[tr]).size!=2:
            raise ValueError("invalid target")
        extra[target+"_Prior"]=np.full(test.sum(),truth[tr].mean())
        for name,cols in GROUPS.items():
            x=z.select(cols).to_numpy()
            if name in ("HGB","CalendarProxy"):
                model=d.HistGradientBoostingClassifier(max_iter=40,max_leaf_nodes=15,min_samples_leaf=100,
                                                        early_stopping=False,random_state=42)
            else:
                model=d.make_pipeline(d.SimpleImputer(strategy="median",keep_empty_features=True),
                                      d.StandardScaler(),d.LogisticRegression(max_iter=500))
            raw=model.fit(x[tr],truth[tr]).predict_proba(x[use])[:,1]
            p,method=calibrate(raw,truth[ca])
            ranking=p
            if name in ("RV60","EWMA"):
                value=z[RV if name=="RV60" else EW].to_numpy()
                ranking=np.where(np.isfinite(value[use]),value[use],np.nanmedian(value[tr]))
            key=target+"_"+name
            extra[key]=p[nc:]
            extra[key+"_skip"]=quota(ranking[nc:],ranking[:nc],position)
            logs.append(dict(month=m,target=target,model=name,ntrain=int(tr.sum()),train_pos=int(truth[tr].sum()),
                ncal=nc,cal_pos=int(truth[ca].sum()),calibration=method,low_rv=lo,high_rv=hi))
        print(m,target,flush=True)
    save(out,"predictions.parquet",pd.concat([frame.reset_index(drop=True),pd.DataFrame(extra)],axis=1))
    save(out,"fold.csv",pd.DataFrame(logs))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    root=args.resume or d.R/("risk_v12d11_"+uuid.uuid4().hex)
    print(root,flush=True)
    cfg=dict(features=GROUPS,targets=TARGETS,source=str(OLD),cache=str(prev.DATA),seed=42,threads=6,
        protocol=v.sha(PLAN),script=v.sha(Path(__file__)),versions=[sklearn.__version__,np.__version__,pl.__version__],
        months=list(range(3,10)),quota=K,calendar_verified=False,logistic_max_iter=500,
        hgb=dict(max_iter=40,max_leaf_nodes=15,min_samples_leaf=100,early_stopping=False))
    d.checkpoint(root,cfg,args.resume)
    z,y=dataset()
    for m in cfg["months"]:
        folder=root/f"2026-{m:02}"
        folder.mkdir(exist_ok=True)
        if (folder/"done.json").exists():
            checks=json.loads((folder/"done.json").read_text())["checks"]
            if not all(v.sha(folder/k)==val for k,val in checks.items()):
                raise ValueError("checkpoint")
            continue
        start=time.monotonic()
        fold(z,y,m,folder)
        d.atomic(folder/"done.json",dict(seconds=time.monotonic()-start,
            checks={p.name:v.sha(p) for p in folder.iterdir()}))
    d.atomic(root/"complete.json",dict(months=cfg["months"]))


if __name__=="__main__":
    main()
