"""D.12 retrospective schedule ablations and offline risk inference."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import adaptive_risk as ar
from adaptive_risk import d,v,T,pl,pd,np,json,time,uuid,prev,diag,save,sklearn
from build_economic_context import context
from summarize_risk_filter import blocks
import joblib

PLAN=Path("docs/plans/V1.2D.12_ECONOMIC_LIQUIDITY.md")
SOURCE=d.R/"risk_v12d11_c6dfce12db4f4a099530fd0ca1de6c6e"
NY="America/New_York"
EXTRA=["minute","weekday","month_number","day_number","utc_hour","phase30","utc_offset"]
FEATURES=ar.FULL+EXTRA
CAL=prev.b.CAL
MODES=["Clock","Calendar","Local","Minus60","Plus60","Week1","Week2"]


def schedule():
    path=prev.DATA/"schedule.csv"
    if v.sha(path)!=json.loads((prev.DATA/"complete.json").read_text())[path.name]:
        raise ValueError("schedule checksum")
    frame=pd.read_csv(path)
    if not frame.cluster_ms.between(d.stamp("2025-12-01"),d.stamp("2026-10-01")-1).all():
        raise ValueError("outside scope")
    return frame


def shifted(frame,mode):
    utc=pd.to_datetime(frame.cluster_ms,unit="ms",utc=True)
    if mode.startswith("Week"):
        local=utc.dt.tz_convert(NY).dt.tz_localize(None)+pd.Timedelta(days=7*int(mode[-1]))
        utc=local.dt.tz_localize(NY).dt.tz_convert("UTC")
    else:
        utc=utc+pd.Timedelta(minutes={"Minus60":-60,"Plus60":60}.get(mode,0))
    times=utc.astype("datetime64[ms, UTC]").astype("int64")
    return {int(t):row for t,row in zip(times,frame.to_dict("records"))
            if d.stamp("2025-12-01")<=t<d.stamp("2026-10-01")}


def proxy(t,frame,mode):
    values=context(t,shifted(frame,mode),[],True)
    if mode=="Local":
        for name in ("next_event_importance","seconds_to_next_event","seconds_since_last_event","seconds_to_next_high"):
            key="seconds_to_next_event" if name=="next_event_importance" else name
            values[name][values[key]>900]=np.nan
    return np.column_stack([values[k] for k in CAL])


def clock(t):
    utc=pd.to_datetime(t,unit="ms",utc=True)
    local=utc.tz_convert(NY)
    minutes=local.hour*60+local.minute
    return np.column_stack([minutes,local.dayofweek,local.month,local.day,utc.hour,
                            minutes%30,(utc.hour-local.hour)%24])


def score(bundle,frame):
    """Input is a D.11 decision frame, already past-only, UTC milliseconds."""
    if bundle["features"]!=FEATURES:
        raise ValueError("schema")
    t=frame[T].to_numpy()
    if (t%1000!=0).any() or np.any(np.diff(t)<=0):
        raise ValueError("timestamps")
    x=np.column_stack([frame.select(ar.FULL).to_numpy(),clock(t)])
    p=bundle["model"].predict_proba(x)[:,1]
    return transform(bundle["calibrator"],p)


def logit(p):
    return np.log(np.clip(p,1e-8,1)/np.clip(1-p,1e-8,1))[:,None]


def transform(model,p):
    return p if model is None else model.predict_proba(logit(p))[:,1]


def main():
    start=time.monotonic()
    out=d.R/("liquidity_v12d12_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    events=schedule()
    z,y=ar.dataset()
    t=z[T].to_numpy()
    actual=y.widen1.to_numpy()
    x=np.column_stack([z.select(ar.FULL).to_numpy(),clock(t)])
    mats={k:proxy(t,events,k) for k in MODES[1:]}
    if not np.allclose(mats["Calendar"],z.select(CAL).to_numpy(),equal_nan=True):
        raise ValueError("calendar mismatch")
    d.atomic(out/"config.json",dict(source=str(SOURCE),plan=v.sha(PLAN),script=v.sha(Path(__file__)),
        features=FEATURES,proxy=CAL,modes=MODES,threads=6,seed=42,versions=[sklearn.__version__,pl.__version__,np.__version__],
        schedule=str(prev.DATA/"schedule.csv"),scheduled=len(events),point_in_time=False,
        hgb=dict(max_iter=40,max_leaf_nodes=15,min_samples_leaf=100,early_stopping=False)))
    folds=[]
    results=[]
    for month in range(3,10):
        tic=time.monotonic()
        tr,ca=ar.edge.split(t,y.end60.to_numpy(),month)
        test=d.split(t,0,month)[2]
        stop=d.stamp(f"2026-{month+1:02}-01")
        folder=SOURCE/f"2026-{month:02}"
        path=folder/"predictions.parquet"
        if v.sha(path)!=json.loads((folder/"done.json").read_text())["checks"][path.name]:
            raise ValueError("D.11 mismatch")
        orig=pl.read_parquet(path)
        frame=y.loc[test,[T,"day","zone","widen1"]].copy()
        frame.loc[frame[T].isin(t[test&(y.end60.to_numpy()>=stop)]),"widen1"]=np.nan
        if not np.array_equal(frame[T],orig[T].to_numpy()) or not np.allclose(
                frame.widen1,orig["widen1"].to_numpy(),equal_nan=True):
            raise ValueError("different test data")
        frame["month"]=month
        for key in ["HGB","CalendarProxy"]:
            frame["D11_"+key]=orig["widen1_"+key].to_numpy()
        for key in MODES:
            data=x if key=="Clock" else np.column_stack([x,mats[key]])
            model=d.HistGradientBoostingClassifier(max_iter=40,max_leaf_nodes=15,min_samples_leaf=100,
                early_stopping=False,random_state=42).fit(data[tr],actual[tr])
            cal=model.predict_proba(data[ca])[:,1]
            if min(actual[ca].sum(),ca.sum()-actual[ca].sum())<20:
                raise ValueError("sparse calibration")
            calibrator=d.LogisticRegression(max_iter=500).fit(logit(cal),actual[ca])
            frame[key]=transform(calibrator,model.predict_proba(data[test])[:,1])
            if key=="Clock" and month==9:
                tmp=out/"clock.tmp"
                joblib.dump(dict(features=FEATURES,model=model,calibrator=calibrator),tmp)
                tmp.replace(out/"clock.joblib")
                check=score(joblib.load(out/"clock.joblib"),z.filter(test))
                if not np.allclose(check,frame[key],rtol=0,atol=1e-12):
                    raise ValueError("clock replay")
        folds.append(dict(month=month,train=int(tr.sum()),cal=int(ca.sum()),test=int(test.sum()),
                          scored=int(frame.widen1.count()),seconds=time.monotonic()-tic))
        save(out,f"predictions_{month:02}.parquet",frame)
        results.append(frame)
        print(month,flush=True)
    save(out,"folds.csv",pd.DataFrame(folds))
    summarize(pd.concat(results),out)
    d.atomic(out/"complete.json",dict(seconds=time.monotonic()-start,sha= v.sha(out/"clock.joblib")))


def summarize(df,out):
    frame=df.dropna(subset=["widen1"]).copy()
    if not frame[MODES].apply(lambda x:x.between(0,1).all()).all():
        raise ValueError("probabilities")
    rows=[]
    daily=[]
    for omit in (False,True):
        f=frame[frame.month!=6] if omit else frame
        cal=f.groupby("day").month.first()
        w=blocks(cal)
        for group,mask in {"all":np.ones(len(f),bool),"near":f.zone!="normal","normal":f.zone=="normal",
                           "imminent":f.zone=="imminent","release":f.zone=="release"}.items():
            sub=f[mask]
            n=sub.groupby("day").size().reindex(cal.index,fill_value=0).to_numpy()
            denom=w@n
            for key in MODES+["D11_HGB","D11_CalendarProxy"]:
                loss=(sub[key]-sub.widen1)**2
                diff=loss-(sub.Clock-sub.widen1)**2
                sums=diff.groupby(sub.day).sum().reindex(cal.index,fill_value=0).to_numpy()
                keep=denom>0
                ci=np.quantile((w@sums)[keep]/denom[keep],[.025,.975])
                rows.append(dict(no_june=omit,group=group,model=key,n=len(sub),days=int((n>0).sum()),
                    rate=sub.widen1.mean(),forecast=sub[key].mean(),brier=loss.mean(),delta=diff.mean(),low=ci[0],high=ci[1]))
                if not omit:
                    daily.append(pd.DataFrame(dict(day=cal.index,month=cal.values,group=group,model=key,n=n,loss_delta=sums)))
    save(out,"contrasts.csv",pd.DataFrame(rows))
    save(out,"daily.csv",pd.concat(daily,ignore_index=True))


if __name__=="__main__":
    main()
