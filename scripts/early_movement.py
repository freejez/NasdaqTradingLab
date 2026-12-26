"""D.8 offline diagnostic on historical D.7 alerts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import train_first_onsets as prev
from train_first_onsets import d,v,T,pl,np,json,pd,time,uuid,diag,spaced
from shock_robustness import draws
import sklearn

SOURCE=d.R/"shock_v12d7_288c0cfb60c34d05b2d68a56f18b5b8d"
PLAN=Path("docs/plans/V1.2D.8_EARLY_MOVEMENT.md")
TIME=["sin_ny","cos_ny"]+[f"session{i}" for i in range(4)]
RV=[f"log_rv{h}" for h in (15,60,300)]
CONTROLS={"ClockRV":TIME+RV,"MotionClockRV":TIME+RV+prev.MOTION}
DIR=CONTROLS["MotionClockRV"]+["imbalance_60","velocity_5","efficiency_60","spread","brownian_30"]
DIR=list(dict.fromkeys(DIR))
SIDES=["Momentum","Forward","Crossing"]
COST=1.


def execution(t,b,a,s):
    i=t.searchsorted(s+200)
    if i>=len(t) or t[i]-s>2000:
        return {}
    end=t[i]+60000
    j=t.searchsorted(end,"right")-1
    if end>t[-1] or end-t[j]>2000 or np.any(np.diff(t[i:j+1])>30000):
        return {}
    bid,ask=b[i:j+1],a[i:j+1]
    if not np.all(np.isfinite(bid)&np.isfinite(ask)&(bid>0)&(ask>=bid)):
        return {}
    mid=(bid+ask)/2
    return dict(entry_ms=int(t[i]),exit_quote_ms=int(t[j]),latency_ms=int(t[i]-s),
        entry_mid=mid[0],entry_spread=ask[0]-bid[0],exit_spread=ask[-1]-bid[-1],
        move=mid[-1]-mid[0],up=mid.max()-mid[0],down=mid[0]-mid.min(),
        long_net=bid[-1]-ask[0]-COST,short_net=bid[0]-ask[-1]-COST)


def outcomes(q,s,events,starts,fire):
    t,b,a=[q[k].to_numpy() for k in ("time_msc","bid","ask")]
    valid=np.isfinite(b)&np.isfinite(a)&(b>0)&(a>=b)
    u=t[valid]
    mid=(b[valid]+a[valid])/2
    def before(ts):
        idx=u.searchsorted(ts,"left")-1
        if np.any(idx<0):
            raise ValueError("unavailable origin")
        return mid[idx]
    origin=before(s)
    fwd=before(s+60000)-origin
    fwd[s+60000>u[-1]]=np.nan
    side=np.full(len(s),np.nan)
    lead=np.full(len(s),np.nan)
    runlead=lead.copy()
    at=lead.copy()
    if len(events):
        ix=events.searchsorted(s,"right")
        ok=(ix<len(events))&(events[ix.clip(max=len(events)-1)]<=s+60000)
        e=events[ix[ok]]
        at[ok]=before(e)
        side[ok]=np.sign(at[ok]-before(e-60000))
        lead[ok]=(e-s[ok])/1000
        start=starts[ix[ok]]
        runlead[ok]=np.where(start>=0,(start-s[ok])/1000,np.nan)
    extra=[]
    for i in np.flatnonzero(fire):
        r=execution(t,b,a,s[i])
        if r and r["latency_ms"]<lead[i]*1000:
            r["entry_to_onset"]=side[i]*(at[i]-r["entry_mid"])
        extra.append({T:s[i],**r})
    return pd.DataFrame({T:s,"fwd":fwd,"side":side,"lead":lead,"runlead":runlead,
                         "signal_to_onset":side*(at-origin)}),extra


def data():
    cfg=json.loads((SOURCE/"config.json").read_text())
    for name,value in cfg["inputs"].items():
        if v.sha(prev.DATA/name)!=value:
            raise ValueError("D.7 cache mismatch")
    z=pl.read_parquet(prev.DATA/"features.parquet").filter(pl.col("risk40")&(pl.col("distance")<25))
    ev=pl.read_parquet(prev.DATA/"events.parquet").filter(pl.col("level")==40)
    dates=json.loads((prev.DATA/"config.json").read_text())["days"]
    archived=[]
    for m in range(3,10):
        folder=SOURCE/f"2026-{m:02}"
        file=folder/"predictions_40.parquet"
        if v.sha(file)!=json.loads((folder/"done.json").read_text())["checks"][file.name]:
            raise ValueError("D.7 forecast mismatch")
        archived.append(pl.read_parquet(file).filter(pl.col("quiet")).select(
            T,"label","Technical","Technical_quiet","zone"))
    old=pl.concat(archived)
    t=z[T].to_numpy()
    if np.any(np.diff(t)<=0) or not d.stamp("2025-12-01")<=t[0]<=t[-1]<d.stamp("2026-10-01"):
        raise ValueError("period")
    if not np.array_equal(t[t>=d.stamp("2026-03-01")],old[T].to_numpy()):
        raise ValueError("cohort")
    fired=old.filter(pl.col("Technical_quiet"))[T].to_numpy()
    chunks=[]
    trades=[]
    for i,day in enumerate(dates):
        path=diag.build.path_for(day)
        start=d.stamp(day)
        s=t[(t>=start)&(t<start+86400000)]
        event=ev.filter(pl.col("day")==day)
        q=pl.read_parquet(path,columns=["time_msc","bid","ask"]).sort("time_msc",maintain_order=True)
        if not start<=q["time_msc"][0]<=q["time_msc"][-1]<start+86400000:
            raise ValueError(day)
        frame,rows=outcomes(q,s,event["event_ms"].to_numpy(),event["run25_ms"].to_numpy(),np.isin(s,fired))
        chunks.append(frame)
        trades.extend(rows)
        if not i%50:
            print(day,flush=True)
    y=pd.concat(chunks,ignore_index=True)
    if not np.array_equal(t,y[T].to_numpy()):
        raise ValueError("misalignment")
    z=z.with_columns(pl.Series("fwd",y.fwd.to_numpy()),pl.Series("side",y.side.to_numpy()))
    ny=pd.to_datetime(t,unit="ms",utc=True).tz_convert("America/New_York")
    phase=2*np.pi*(ny.hour*60+ny.minute)/1440
    z=z.with_columns(pl.Series("sin_ny",np.sin(phase)),pl.Series("cos_ny",np.cos(phase)),
        *[(pl.col("session")==i).cast(pl.Int8).alias(f"session{i}") for i in range(4)],
        *[pl.col(f"past_rv_{h}s").log1p().alias(f"log_rv{h}") for h in (15,60,300)])
    return z,old,y,pd.DataFrame(trades)


def logistic(x,labels,train,predict,cols):
    clf=d.make_pipeline(d.SimpleImputer(strategy="median",keep_empty_features=True),
                        d.StandardScaler(),d.LogisticRegression(max_iter=500))
    a=x.select(cols).to_numpy()
    return clf.fit(a[train],labels[train]).predict_proba(a[predict])[:,1]


def fold(z,old,m):
    t=z[T].to_numpy()
    y=z["y40"].to_numpy()
    train,cal,test=d.split(t,60,m)
    tr=train&np.isfinite(y)
    ca=cal&np.isfinite(y)
    mask=d.split(t,0,m)[2]
    frame=old.filter((pl.col(T)>=t[mask][0])&(pl.col(T)<=t[mask][-1]))
    out=pd.DataFrame(frame.to_dict(as_series=False))
    if not np.allclose(out.label,np.where(test[mask],y[mask],np.nan),equal_nan=True):
        raise ValueError("label disagreement")
    info=dict(month=m,train=int(tr.sum()),cal=int(ca.sum()),test=int(mask.sum()))
    for name,cols in CONTROLS.items():
        p=logistic(z,y,tr,ca|mask,cols)
        threshold=float(np.quantile(p[:ca.sum()],.99,method="higher"))
        info[name]=threshold
        out[name]=p[ca.sum():]
        out[name+"_quiet"]=spaced(t[mask],out[name].to_numpy()>threshold,60)
    out["Momentum"]=np.where(z["velocity_5"].to_numpy()[mask]>=0,1,-1)
    for name,c in [("Forward","fwd"),("Crossing","side")]:
        values=z[c].to_numpy()
        fit=tr&np.isfinite(values)&(values!=0)
        if c=="side":
            fit &= y==1
        info[name]=int(fit.sum())
        p=logistic(z,values>0,fit,mask,DIR)
        out[name+"_p"]=p
        out[name]=np.where(p>=.5,1,-1)
    out["month"]=m
    out["day"]=out[T]//86400000
    return out,info


def run():
    start=time.monotonic()
    out=d.R/("early_v12d8_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    d.atomic(out/"config.json",dict(source=str(SOURCE),data=str(prev.DATA),ticks=str(d.TICKS),
        metadata="data/metadata/live_NAS100.r_inspection.json",versions=[np.__version__,sklearn.__version__,pl.__version__],
        code=v.sha(Path(__file__)),protocol=v.sha(PLAN),seed=42,threads=6,features=CONTROLS,
        direction=DIR,logistic_max_iter=500,cost_points=COST,latency_ms=200))
    z,old,y,trades=data()
    frames=[]
    folds=[]
    for m in range(3,10):
        frame,info=fold(z,old,m)
        frames.append(frame)
        folds.append(info)
        print(m,flush=True)
    scores=pd.concat(frames,ignore_index=True)
    alerts=scores[scores.Technical_quiet].merge(y,on=T,validate="1:1").merge(trades,on=T,validate="1:1")
    if len(alerts)!=scores.Technical_quiet.sum():
        raise ValueError("lost alert")
    known=alerts.label.notna()
    if not np.array_equal(alerts.side.notna()[known],alerts.label[known].astype(bool)):
        raise ValueError("direction mismatch")
    for k in SIDES:
        alerts[k+"_net"]=np.where(alerts[k]>0,alerts.long_net,alerts.short_net)
        alerts[k+"_gross"]=alerts[k]*alerts.move
        alerts[k+"_mfe"]=np.where(alerts[k]>0,alerts.up,alerts.down)
        alerts[k+"_mae"]=np.where(alerts[k]>0,alerts.down,alerts.up)
    for name,x in [("predictions.parquet",scores),("alerts.parquet",alerts),("folds.csv",pd.DataFrame(folds))]:
        d.atomic(out/name,pl.DataFrame(x.to_dict("list")))
    d.atomic(out/"complete.json",dict(seconds=time.monotonic()-start,alerts=len(alerts),
        checks={p.name:v.sha(p) for p in out.iterdir()}))


if __name__=="__main__":
    run()
