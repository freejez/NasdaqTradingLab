"""September D.18 offline day batches and chronological Shadow replay."""
import sys,ctypes
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liquidity_shadow as sh
import liquidity_indicator as li
from liquidity_shadow import T,d,v,pl,np,pd,time,uuid,save,json
from liquidity_indicator import ar,study,diag

PLAN=Path("docs/plans/V1.2D.18_TICKS.md")
START=d.stamp("2026-09-01")
DAY=86400000


def peak_mb():
    from ctypes import wintypes as w
    class Counters(ctypes.Structure):
        _fields_=[("cb",w.DWORD),("faults",w.DWORD),("peak",ctypes.c_size_t),("other",ctypes.c_size_t*7)]
    c=Counters()
    c.cb=ctypes.sizeof(c)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(w.HANDLE(-1),ctypes.byref(c),c.cb):
        raise OSError("memory counters")
    return c.peak/2**20


def validate(q,start):
    t,b,a=[q[k].to_numpy() for k in ("time_msc","bid","ask")]
    if not len(t) or np.any(np.diff(t)<0) or not START<=start<=t[0]<=t[-1]<start+DAY<=sh.STOP:
        raise ValueError("UTC order")
    if not (np.isfinite(b)&np.isfinite(a)&(b>0)&(a>=b)).all():
        raise ValueError("invalid quote")
    return t,b,a


def prepare(x):
    minutes=study.clock(x[T].to_numpy())[:,0]
    phase=2*np.pi*minutes/1440
    sessions=np.searchsorted([570,630,960],minutes,side="right")
    return x.with_columns(pl.Series("sin_ny",np.sin(phase)),pl.Series("cos_ny",np.cos(phase)),
        *[pl.Series(f"session{i}",(sessions==i).astype(np.int8)) for i in range(4)],
        pl.col(ar.RV).log1p().alias("log_rv"),pl.col(ar.EW).log1p().alias("log_ew"),
        (pl.col("velocity_60").abs()*60).alias("distance"),
        pl.col("velocity_5").abs().alias("speed"),pl.col("acceleration_5").abs().alias("accel"))


def readiness(t,s):
    starts=t[np.r_[True,np.diff(t)>30000]]
    idx=starts.searchsorted(s,"left")-1
    if np.any(idx<0) or np.any(s-starts[idx]<121000) or np.any(s-t[t.searchsorted(s)-1]>1000):
        raise ValueError("unready feature")
    return len(starts)-1


def process(day,bundle,inject=False):
    start=d.stamp(day)
    if not START<=start<sh.STOP:
        raise ValueError(day)
    tic=time.perf_counter()
    path=diag.build.path_for(day)
    q=pl.read_parquet(path,columns=["time_msc","bid","ask"]).sort("time_msc",maintain_order=True)
    t,b,a=validate(q,start)
    x=li.eligible(q)
    z=prepare(x)
    s=z[T].to_numpy()
    gaps=readiness(t,s)
    built=time.perf_counter()
    p=study.score(bundle,z)
    scored=time.perf_counter()
    paths=ar.rf.path_stats(t,b,a,s)
    end=paths.end60.to_numpy()
    y=np.where(end>0,(paths.widen>=1-1e-9).astype(float),np.nan)
    f=pd.DataFrame({T:s,"Clock":p,"end60":end,"widen1":y})
    cut=start+12*3600000
    prefix=li.eligible(q.filter(pl.col("time_msc")<cut))
    if not prefix.equals(x.filter(pl.col(T)<=cut)):
        raise ValueError("prefix "+day)
    i=len(x)//2
    tick=time.perf_counter()
    score=li.risk(bundle,x.slice(i,1))
    ms=1000*(time.perf_counter()-tick)
    if abs(score-p[i])>1e-12:
        raise ValueError("single row")
    if inject:
        slot=int(s[i])
        g=q.filter((pl.col("time_msc")<slot-30000)|(pl.col("time_msc")>=slot+30000))
        tg,_,_=validate(g,start)
        signals=li.eligible(g)[T].to_numpy()
        if readiness(tg,signals)<=gaps or slot in signals or not np.any(signals>slot):
            raise ValueError("injected gap")
    return f,z,dict(day=day,ticks=len(t),signals=len(s),gaps=gaps,prefix=len(prefix),invalid=int((end<0).sum()),
                    build_s=built-tic,batch_ms=1000*(scored-built),single_ms=ms,sha=v.sha(path),injected=inject)


def main():
    start=time.monotonic()
    out=d.R/("ticks_v12d18_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    bundle=li.load()
    days=[day for day in json.loads((ar.prev.DATA/"config.json").read_text())["days"] if day.startswith("2026-09-")]
    src=sh.SOURCE/"predictions.parquet"
    feat=ar.prev.DATA/"features.parquet"
    if v.sha(src)!=json.loads((sh.SOURCE/"complete.json").read_text())["sha"] or v.sha(feat)!=json.loads(
            (ar.edge.old.SOURCE/"config.json").read_text())["inputs"][feat.name]:
        raise ValueError("archive")
    d.atomic(out/"config.json",dict(days=days,plan=v.sha(PLAN),script=v.sha(Path(__file__)),threads=6,
        model=li.DIGEST,features=study.FEATURES,reference=str(src),feature_archive=str(feat)))
    frames=[]
    features=[]
    stats=[]
    for i,day in enumerate(days):
        f,z,row=process(day,bundle,i==0)
        print(day,len(f),flush=True)
        frames.append(f)
        features.append(z.select(T,*ar.FULL))
        stats.append(row)
    f=pd.concat(frames,ignore_index=True)
    z=pl.concat(features)
    ref=pl.read_parquet(src).filter(pl.col(T)>=START)
    if not np.array_equal(f[T],ref[T].to_numpy()):
        raise ValueError("grid")
    orig=pl.read_parquet(feat).filter(pl.col(T)>=START)
    matched=z.select(T).join(orig,on=T,how="left",validate="1:1",maintain_order="left")
    expected=prepare(matched)
    for k in ar.FULL:
        np.testing.assert_allclose(z[k].to_numpy(),expected[k].to_numpy(),rtol=0,atol=1e-12,err_msg=k)
    for k in ["Clock","end60","widen1"]:
        np.testing.assert_allclose(f[k],ref[k].to_numpy(),rtol=0,atol=1e-12,err_msg=k)
    f["day"]=f[T]//DAY
    f["Nominal"]=ref["Nominal"].to_numpy()
    result=sh.run(f,out,"Nominal",v.sha(out/"config.json"))
    save(out,"daily.csv",pd.DataFrame(stats))
    save(out,"predictions.parquet",result)
    d.atomic(out/"complete.json",dict(seconds=time.monotonic()-start,peak_mb=peak_mb(),n=len(f),
        scored=int(result.loss.count()),brier=result.loss.mean(),sha=v.sha(out/"predictions.parquet")))


if __name__=="__main__":
    main()
