"""D.7 walk-forward first onset forecast. No reserved partitions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_first_onsets as b
from build_first_onsets import d,v,T,pl,np,json,pd,time,uuid,diag,LEVELS
from shock_robustness import spaced
import argparse, sklearn

MOTION=["distance","speed","accel","velocity_60","velocity_5","acceleration_5"]
TECH=d.F+["distance","speed","accel","session"]
GROUPS={"Distance":["distance"],"Motion":MOTION,"Technical":TECH,"CalendarProxy":TECH+b.CAL}
DATA=d.R/"first_onsets_30482397600b4e929c4136d2074fcc7f"


def conditional(p,y,cal,groups):
    # Shrink local event-rate corrections toward identity with 20 pseudo-events.
    out=p.copy()
    for g in np.unique(groups):
        here=groups==g
        sample=here&cal
        ratio=(20+y[sample].sum())/(20+p[sample].sum())
        out[here]=np.clip(p[here]*ratio,0,1)
    return out


def forecast(z,level,month):
    t=z[T].to_numpy()
    y=z[f"y{level}"].to_numpy()
    risk=z[f"risk{level}"].to_numpy()
    train,cal,test=d.split(t,60,month)
    train &= risk&np.isfinite(y)
    if np.unique(y[train]).size!=2:
        raise ValueError("insufficient training classes")
    _,c,u=d.split(t,0,month)
    use=(c|u)&risk
    x=z.filter(use)
    labels=np.where((cal|test)[use],y[use],np.nan)
    fitcal=cal[use]&np.isfinite(labels)
    vol=z["past_rv_60s"].to_numpy()[train]
    median=np.nanmedian(vol)
    rv=x["past_rv_60s"].to_numpy()
    regime=x["session"].to_numpy()*3+np.where(np.isfinite(rv),rv>median,2)
    scores={"Prior":np.full(len(x),y[train].mean())}
    for model,cols in GROUPS.items():
        clf=(d.make_pipeline(d.SimpleImputer(strategy="median",keep_empty_features=True),
             d.StandardScaler(),d.LogisticRegression(max_iter=500)) if model in ["Distance","Motion"]
             else d.HistGradientBoostingClassifier(max_iter=40,max_leaf_nodes=15,min_samples_leaf=100,
                 early_stopping=False,random_state=42))
        clf.fit(z.select(cols).to_numpy()[train],y[train])
        scores[model]=clf.predict_proba(x.select(cols).to_numpy())[:,1]
    scores["Conditional"]=conditional(scores["Technical"],labels,fitcal,regime)
    if not all(np.all((p>=0)&(p<=1)) for p in scores.values()):
        raise ValueError("invalid p")
    info=dict(month=month,level=level,train=int(train.sum()),positive=int(y[train].sum()),
              calibration=int(fitcal.sum()),cal_positive=int(labels[fitcal].sum()),median_rv=median)
    return x,labels,scores,fitcal,u[use],regime,info


def zone(x):
    n=x["seconds_to_next_event"].to_numpy()
    s=x["seconds_since_last_event"].to_numpy()
    return np.select([s<=60,n<=60,n<=900,s<=900],["release","imminent","pre","post"],default="normal")


def evaluate(z,events,month,h,out):
    x,y,scores,cal,test,regime,info=forecast(z,h,month)
    t=x[T].to_numpy()[test]
    actual=y[test]
    valid=np.isfinite(actual)
    quiet=x["distance"].to_numpy()<25
    zones=zone(x)[test]
    stamp=d.stamp(f"2026-{month:02}-01")
    stop=d.stamp(f"2026-{month+1:02}-01")
    ev=events.filter((pl.col("level")==h)&(pl.col("event_ms")>=stamp)&(pl.col("event_ms")<stop))
    e=ev["event_ms"].to_numpy()
    start=ev["run25_ms"].to_numpy()
    truth=e.searchsorted(t+60000,"right")>e.searchsorted(t,"right")
    if not np.array_equal(truth[valid],actual[valid]):
        raise ValueError("target mismatch")
    frame={T:t,"end_ms":t+60000,"label":actual,"quiet":quiet[test],"zone":zones,
           "regime":regime[test],"session":x["session"].to_numpy()[test]}
    rows=[]
    for name,p in scores.items():
        frame[name]=p[test]
        if name=="Prior":
            continue
        for subset,mask in [("all",np.ones(len(x),bool)),("quiet",quiet)]:
            if not (cal&mask).any():
                raise ValueError("empty calibration group")
            threshold=np.quantile(p[cal&mask],.99,method="higher")
            # No future quality filter before cooldown.
            fire=spaced(t,mask[test]&(p[test]>threshold),60)
            frame[name+"_"+subset]=fire
            active=mask[test]&valid
            hit=diag.latest(t[fire&valid],e)
            caught=hit>=0
            eligible=diag.latest(t[active],e)>=0
            n=(fire&valid).sum()
            if actual[fire&valid].sum()!=caught.sum():
                raise ValueError("nonunique episode matches")
            rows.append(dict(month=month,level=h,model=name,subset=subset,threshold=threshold,
                alerts=int(n),unknown=int((fire&~valid).sum()),caught=int(caught.sum()),
                eligible=int(eligible.sum()),total=len(e),before25=int(((start>hit)&caught).sum()),
                censored=int(((start<0)&caught).sum()),
                lead50=float(np.median((e[caught]-hit[caught])/1000)) if caught.any() else None))
    d.atomic(out/f"predictions_{h}.parquet",pl.DataFrame(frame))
    return rows,info


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    root=args.resume or d.R/("shock_v12d7_"+uuid.uuid4().hex)
    print(root,flush=True)
    inputs=json.loads((DATA/"complete.json").read_text())
    if not all(v.sha(DATA/file)==digest for file,digest in inputs.items()):
        raise ValueError("input mismatch")
    cfg=dict(inputs=inputs,source=str(DATA),script=v.sha(Path(__file__)),protocol=v.sha(b.PLAN),
             features=GROUPS,seed=42,threads=6,months=list(range(3,10)),proxy_verified=False,
             runtime=[sklearn.__version__,np.__version__,pl.__version__],
             hgb=dict(max_iter=40,max_leaf_nodes=15,min_samples_leaf=100,early_stopping=False))
    d.checkpoint(root,cfg,args.resume)
    z=pl.read_parquet(DATA/"features.parquet")
    events=pl.read_parquet(DATA/"events.parquet")
    if not d.stamp("2025-12-01")<=z[T].min()<=z[T].max()<d.stamp("2026-10-01"):
        raise ValueError("period")
    for month in cfg["months"]:
        folder=root/f"2026-{month:02}"
        folder.mkdir(exist_ok=True)
        if (folder/"done.json").exists():
            checks=json.loads((folder/"done.json").read_text())["checks"]
            if not all(v.sha(folder/k)==digest for k,digest in checks.items()):
                raise ValueError("checkpoint")
            continue
        start=time.monotonic()
        rows=[]
        folds=[]
        for h in LEVELS:
            batch,info=evaluate(z,events,month,h,folder)
            rows.extend(batch)
            folds.append(info)
            print(month,h,flush=True)
        d.atomic(folder/"alerts.csv",pl.DataFrame(rows))
        d.atomic(folder/"folds.csv",pl.DataFrame(folds))
        d.atomic(folder/"done.json",dict(seconds=time.monotonic()-start,
            checks={p.name:v.sha(p) for p in folder.iterdir()}))
    d.atomic(root/"complete.json",dict(months=cfg["months"]))


if __name__=="__main__":
    main()
