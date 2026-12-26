"""D.4 causal walk-forward research and fixed candidate export."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_causal_shocks as build
from build_causal_shocks import d, v, H, T, SOURCE, np, pl, json, time, uuid
from freeze_shocks import fit
from shock_robustness import spaced, draws
import joblib, argparse, pandas as pd, sklearn

PLAN=Path("docs/plans/V1.2D.4_CAUSAL_RETRAINING.md")
MODELS=v.NAMES
MEMBERS=["LogTechnical","Technical","Temporal"]
Q=[.99,.995,.999]


def partitions(t,h,month):
    # Month 10 is a boundary only: no October files or inference.
    a,b=[d.stamp(f"2026-{i:02}-01") for i in (month-1,month)]
    end=t+h*1000
    return end<a,(t>=a)&(end<b)


def load(cache):
    cfg=json.loads((cache/"config.json").read_text())
    dates=cfg["days"]
    if dates!=json.loads((SOURCE/"config.json").read_text())["days"]:
        raise ValueError("incomplete dates")
    if not (cache/"complete.json").exists():
        raise ValueError("unfinished cache")
    audit=[]
    files=[]
    for day in dates:
        build.path_for(day)
        p=cache/(day+".parquet")
        r=json.loads((cache/(day+".json")).read_text())
        if v.sha(p)!=r["sha"] or r["day"]!=day:
            raise ValueError(day)
        audit.append(r)
        files.append(p)
    z=pl.read_parquet(files)
    t=z[T].to_numpy()
    if np.any(np.diff(t)<=0) or t[-1]>=d.stamp("2026-10-01"):
        raise ValueError("bad chronology")
    return z,audit


def purge_end(x,month):
    end=d.stamp(f"2026-{month+1:02}-01")
    return x.with_columns([
        pl.when(pl.col(T)+1000*h<end).then(pl.col(f"y{h}")).otherwise(float("nan")).alias(f"y{h}")
        for h in H])


def train(z,month,out):
    t=z[T].to_numpy()
    _,cal=partitions(t,0,month)
    test=d.split(t,0,month)[2] if month<10 else np.zeros(len(t),bool)
    x=z.filter(cal|test)
    if month<10:
        x=purge_end(x,month)
    nc=cal.sum()
    arrays={k:x.select(d.GROUPS[k]).to_numpy() for k in MEMBERS}
    scores={name:[] for name in MODELS+["Historical","Volatility"]}
    rows=[]
    for h in H:
        y=z[f"y{h}"].to_numpy()
        tr,ca=partitions(t,h,month)
        tr &= np.isfinite(y)
        ca &= np.isfinite(y)
        if min(y[ca].sum(),ca.sum()-y[ca].sum())<20:
            raise ValueError("insufficient calibration events")
        train_x=z.filter(tr)
        yy=y[tr]
        bundle={k:fit(train_x,yy,k) for k in MEMBERS}
        raw=[bundle[k].predict_proba(arrays[k])[:,1] for k in MEMBERS]
        iso=d.IsotonicRegression(out_of_bounds="clip").fit(raw[0][ca[cal|test]],y[ca])
        bundle["isotonic"]=iso
        scores[MODELS[0]].append(np.mean(raw,axis=0))
        scores[MODELS[1]].append(iso.predict(raw[0]))
        baseline=d.models(train_x,yy,x)
        for key in ["Historical","Session","Volatility"]:
            name,p=next(baseline)
            if name!=key:
                raise ValueError(name)
            if key in scores:
                scores[key].append(p)
        rows.append(dict(h=h,training=len(yy),positives=int(yy.sum()),cal=int(ca.sum()),
                         cal_positive=int(y[ca].sum()),test=int((test&np.isfinite(y)).sum())))
        if month==10:
            tmp=out/f"{h}.tmp"
            joblib.dump(bundle,tmp,compress=2)
            tmp.replace(out/f"{h}.joblib")
        print(month,h,flush=True)
    d.atomic(out/"folds.csv",pl.DataFrame(rows))
    return x,nc,{k:d.project(np.column_stack(a)) for k,a in scores.items()}


def populations(x):
    delta=np.abs(x["velocity_60"].to_numpy()*60)
    return dict(all=np.ones(len(x),bool),early=delta<40,strong=delta<25)


def thresholds(x,nc,scores):
    valid=np.isfinite(x["y60"].to_numpy()[:nc])
    for name in MODELS:
        for pop,mask in populations(x).items():
            values=scores[name][:nc,H.index(60)][valid&mask[:nc]]
            for q in Q:
                yield dict(model=name,subset=pop,q=q,
                           threshold=float(np.quantile(values,q,method="higher")))


def alerts(x,nc,scores,rules,days,out):
    events=np.array([e for row in days for e in row["events"]],dtype=np.int64)
    hours=sum(row["seconds"] for row in days)/3600
    s=x[T].to_numpy()[nc:]
    valid=np.isfinite(x["y60"].to_numpy()[nc:])
    rows=[]
    fires={T:s}
    for r in rules:
        pop=r["subset"]
        model=r["model"]
        eligible=populations(x)[pop][nc:]
        p=scores[model][nc:,H.index(60)]
        fired=spaced(s,eligible&(p>r["threshold"]),60)
        fires[f"{model}_{pop}_{r['q']}"]=fired
        keep=eligible&valid
        _,stats=d.episodes(s[keep],fired[keep],events,60)
        rows.append(dict(**r,hours=hours,eligible=int(stats["eligible"]),caught=stats["caught"],
                         alerts=int(fired[valid].sum()),unknown=int(fired[~valid].sum()),false=stats["false"]))
    d.atomic(out/"alerts.parquet",pl.DataFrame(fires))
    d.atomic(out/"events.csv",pl.DataFrame(rows))


def evaluate(x,nc,scores,month,out):
    test=x.slice(int(nc))
    s=test[T].to_numpy()
    days=s//86400000
    daily=[]
    results={T:s}
    for j,h in enumerate(H):
        y=test[f"y{h}"].to_numpy()
        results[f"y{h}"]=y
        old=pl.read_parquet(SOURCE/f"2026-{month:02}"/f"predictions_{h}.parquet")
        _,i,k=np.intersect1d(s,old[T].to_numpy(),return_indices=True)
        old_y=old["label"].to_numpy()[k]
        shared=np.isfinite(old_y)&np.isfinite(y[i])
        if np.any(old_y[shared]!=y[i][shared]):
            raise ValueError("conflicting targets")
        common=np.zeros(len(s),bool)
        common[i[shared]]=True
        for model,mat in scores.items():
            p=mat[nc:,j]
            results[f"{model}_{h}"]=p
            old_p=np.full(len(s),np.nan)
            if model in MODELS:
                old_p[i]=old[model+"_projected"].to_numpy()[k]
            for day in np.unique(days):
                ok=(days==day)&np.isfinite(y)
                both=(days==day)&common
                daily.append(dict(day=int(day),month=month,h=h,model=model,n=int(ok.sum()),
                    positive=int(y[ok].sum()),loss=float(((y[ok]-p[ok])**2).sum()),
                    common=int(both.sum()),common_loss=float(((y[both]-p[both])**2).sum()),
                    old_loss=float(((y[both]-old_p[both])**2).sum())))
    if month==9:
        manifest,bundles=v.load()
        previous=v.predict(test,manifest,bundles)
        for model in MODELS:
            for h in H:
                results[f"D2_{model}_{h}"]=previous[f"{model}_{h}"]
            results["D2_fire_"+model]=previous[model+"_fire"]
    d.atomic(out/"daily.csv",pl.DataFrame(daily))
    d.atomic(out/"predictions.parquet",pl.DataFrame(results))


def freeze(x,scores,rules,out):
    base=json.loads((v.FROZEN/"manifest.json").read_text())
    m={k:base[k] for k in ["features","members","horizons","projection","primary","comparator",
                             "primary_population","exploratory","horizon","operator","cooldown_seconds"]}
    m.update(training="Dec 2025 through August 2026",calibration="September 2026",
        thresholds=[r for r in rules if r["q"]==.99],sha256={},purpose="research only",
        versions=[sklearn.__version__,np.__version__,pl.__version__])
    models=[]
    for h in H:
        file=out/f"{h}.joblib"
        m["sha256"][file.name]=v.sha(file)
        models.append(joblib.load(file))
    preds=v.predict(x,m,models)
    for name in MODELS:
        if not np.allclose(scores[name],np.column_stack([preds[f"{name}_{h}"] for h in H]),atol=1e-12,rtol=0):
            raise ValueError("serialized predictions differ")
    d.atomic(out/"manifest.json",m)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    root=args.resume or d.R/("shock_v12d4_"+uuid.uuid4().hex)
    print(root,flush=True)
    z,audit=load(args.cache)
    cfg=dict(cache=str(args.cache),legacy=str(SOURCE),source=v.sha(args.cache/"config.json"),
        versions=[sklearn.__version__,np.__version__,pl.__version__],seed=42,threads=6,
        code={str(p):v.sha(p) for p in (Path(__file__),Path(d.__file__),Path(v.__file__),
              Path("scripts/freeze_shocks.py"),Path("scripts/shock_robustness.py"),PLAN)},
        features={k:d.GROUPS[k] for k in MEMBERS},quantiles=Q,months=list(range(3,10)),
        horizons=list(H),params=json.loads((SOURCE/"config.json").read_text())["hgb"])
    d.checkpoint(root,cfg,args.resume)
    d.atomic(root/"audit.json",audit)
    for m in range(3,11):
        out=root/(f"2026-{m:02}" if m<10 else "frozen")
        out.mkdir(exist_ok=True)
        if (out/"done.json").exists():
            checks=json.loads((out/"done.json").read_text())["checks"]
            if all((out/k).exists() and v.sha(out/k)==value for k,value in checks.items()):
                continue
            raise ValueError("corrupt checkpoint")
        start=time.monotonic()
        x,nc,scores=train(z,m,out)
        rules=list(thresholds(x,nc,scores))
        if m<10:
            alerts(x,nc,scores,rules,[r for r in audit if r["day"].startswith(out.name)],out)
            evaluate(x,nc,scores,m,out)
        else:
            freeze(x,scores,rules,out)
        d.atomic(out/"done.json",dict(seconds=time.monotonic()-start,
            checks={p.name:v.sha(p) for p in out.iterdir() if p.name!="done.json"}))
    d.atomic(root/"complete.json",dict(months=cfg["months"],frozen=True))


if __name__=="__main__":
    main()
