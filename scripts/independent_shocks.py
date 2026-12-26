"""D.5 locked D.4 candidate evaluation. No training or threshold selection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import validate_shocks as v
from validate_shocks import d, T, NAMES, np, pd, pl, joblib, json, time, uuid, sha
import argparse
import sklearn

SOURCE=Path("reports/shock_v12d4_f3be3ece01d849b0b64f86550ecaf079")
PLAN=Path("docs/plans/V1.2D.5_OCTOBER_VALIDATION.md")
LOCK="4a0f2cafc9d214d0d337eff48718503d8a2a4b1171d4d7f59ef45d7e24f5a64a"
MANIFEST="75b867f4b2fd39444e70b251faa234f4f1c243cb2969b37a7ba9326a6066335e"


def inputs(month):
    if month not in (9,10):
        raise ValueError("outside protocol")
    dates=pd.bdate_range(f"2026-{month:02}-01",f"2026-{month:02}-30")
    return {str(t.date()):d.TICKS/f"year=2026/month={month:02}/day={t.day:02}.parquet" for t in dates}


def load():
    folder=SOURCE/"frozen"
    path=folder/"manifest.json"
    if sha(PLAN)!=LOCK or sha(path)!=MANIFEST:
        raise ValueError("protocol or manifest mismatch")
    m=json.loads(path.read_text())
    if m["versions"]!=[sklearn.__version__,np.__version__,pl.__version__]:
        raise ValueError("unexpected runtime")
    if m["features"]!={k:d.GROUPS[k] for k in m["members"]} or m["horizons"]!=list(d.core.H):
        raise ValueError("schema mismatch")
    models=[]
    for h in d.core.H:
        f=folder/f"{h}.joblib"
        if sha(f)!=m["sha256"][f.name]:
            raise ValueError(f.name)
        models.append(joblib.load(f))
    return m,models


def replay(day,p,m,models):
    q=pl.read_parquet(p,columns=["time_msc","bid","ask"]).sort("time_msc",maintain_order=True)
    t,b,a=[q[c].to_numpy() for c in q.columns]
    start=d.stamp(day)
    end=start+86400000
    if not len(t) or not start<=t[0]<=t[-1]<end or np.any(np.diff(t)<0):
        raise ValueError("invalid tick partition "+day)
    x=v.session(v.candidates(q),start)
    s=x[T].to_numpy()
    if not len(s) or (np.diff(s)<=0).any():
        raise ValueError("invalid signals "+day)
    cut=s[len(s)//2]
    first=v.candidates(q.filter(pl.col("time_msc")<cut))
    left=x.filter(pl.col(T)<=cut)
    if not np.array_equal(first[T].to_numpy(),left[T].to_numpy()) or not np.allclose(
            first.select(d.F).to_numpy(),left.select(d.F).to_numpy(),equal_nan=True,rtol=1e-10,atol=1e-10):
        raise ValueError("future feature "+day)
    pred=v.predict(x,m,models)
    grid,flags,segments=d.core.dense_shocks(t,b,a)
    keep=grid<end
    stats=v.evaluate(pred,grid[keep],flags[keep],segments[keep])
    stats.update(day=day,ticks=len(t),prefix=len(first),onsets=int(flags[keep].sum()),
                 positive=int(np.nansum(pred["label"])))
    return pl.DataFrame(pred),stats


def verify(frame,stats):
    s=frame[T].to_numpy()
    y=frame["label"].to_numpy()
    ok=np.isfinite(y)
    if ok.sum()!=stats["scored"] or not np.isin(y[ok],[0,1]).all():
        raise ValueError("label mismatch")
    for name in NAMES:
        fire=frame[name+"_fire"].to_numpy()
        if (np.diff(s[fire])<60000).any() or (fire&ok).sum()!=stats[name+"_alerts"]:
            raise ValueError("cadence mismatch")
        if (fire&(y==0)).sum()!=stats[name+"_false"]:
            raise ValueError("false count mismatch")
        p=frame[name+"_60"].to_numpy()
        if not np.isclose(np.nansum((p-y)**2),stats[name+"_loss"]):
            raise ValueError("loss mismatch")


def run(month):
    m,models=load()
    files=inputs(month)
    if len(files)!=22 or not all(p.is_file() for p in files.values()):
        raise ValueError("incomplete coverage")
    code={str(p):sha(p) for p in [Path(__file__),Path(v.__file__),Path(d.__file__),Path(d.core.__file__),
        Path("scripts/shock_robustness.py"),Path("src/research/regime/engine.py"),
        Path("src/ml/temporal.py"),Path("src/research/adaptive.py")]}
    ident=dict(month=month,protocol=LOCK,manifest=MANIFEST,code=code,seed=42,threads=6,
               bootstrap=10000,block=5,features=m["features"],thresholds=m["thresholds"])
    if month==10:
        rehearsal=json.loads((d.R/"shock_v12d5_rehearsal"/"complete.json").read_text())
        if rehearsal["code"]!=code or rehearsal["protocol"]!=LOCK or rehearsal["manifest"]!=MANIFEST:
            raise ValueError("rehearsal changed")
    root=d.R/("shock_v12d5_october" if month==10 else "shock_v12d5_rehearsal")
    root.mkdir(exist_ok=True)
    config=root/"config.json"
    if (root/"complete.json").exists():
        raise ValueError("evaluation already completed")
    ident["inputs"]={day:dict(path=str(p),sha=sha(p)) for day,p in files.items()}
    if config.exists() and json.loads(config.read_text())!=ident:
        raise ValueError("incompatible resume")
    d.atomic(config,ident)
    start=time.monotonic()
    rows=[]
    for day,p in files.items():
        dest=root/(day+".parquet")
        done=root/(day+".json")
        if done.exists():
            row=json.loads(done.read_text())
            if sha(dest)!=row["sha"]:
                raise ValueError("corrupt daily checkpoint")
        else:
            frame,row=replay(day,p,m,models)
            d.atomic(dest,frame)
            row["sha"]=sha(dest)
            d.atomic(done,row)
        verify(pl.read_parquet(dest),row)
        rows.append(row)
        print(day,flush=True)
    if month==9:
        ref=pl.read_parquet(SOURCE/"2026-09/predictions.parquet")
        x=pl.read_parquet(sorted(root.glob("*.parquet")))
        cols=[name+f"_{h}" for name in NAMES for h in d.core.H]
        if not np.array_equal(x[T].to_numpy(),ref[T].to_numpy()) or not np.allclose(
                x.select(cols).to_numpy(),ref.select(cols).to_numpy(),rtol=0,atol=1e-12):
            raise ValueError("September reference mismatch")
    df=pd.DataFrame(rows)
    result=v.decision(df)
    result.update(seconds=time.monotonic()-start,protocol=LOCK,manifest=MANIFEST,
                  code=code,rehearsal=month==9,totals=df.sum(numeric_only=True).to_dict())
    d.atomic(root/"daily.csv",pl.DataFrame(rows))
    d.atomic(root/"complete.json",result)
    print(root)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--authorized-october",action="store_true")
    run(10 if parser.parse_args().authorized_october else 9)
