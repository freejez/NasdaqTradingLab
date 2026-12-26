"""Local D.12 scorer on an eligible decision, with September prefix replay."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import calendar_liquidity as study
from calendar_liquidity import T,d,v,ar,np,pd,pl,joblib,time,uuid,diag

ROOT=Path("reports/liquidity_v12d12_cb18e7af3c1845869df95db0fdd940c1")
DIGEST="1c21a0047964b016a904fa8ceecfa4df2bd579e35d9639c181bc83407952fc00"


def load():
    f=ROOT/"clock.joblib"
    if v.sha(f)!=DIGEST:
        raise ValueError("unexpected model")
    return joblib.load(f)


def prepare(row):
    """One completed D.4 feature row, eligibility and spacing handled upstream."""
    if len(row)!=1:
        raise ValueError("expected one eligible decision")
    ny=pd.Timestamp(int(row[T][0]),unit="ms",tz="UTC").tz_convert(study.NY)
    minutes=ny.hour*60+ny.minute
    session=int(np.searchsorted([570,630,960],minutes,side="right"))
    phase=2*np.pi*minutes/1440
    return row.with_columns(pl.lit(np.sin(phase)).alias("sin_ny"),pl.lit(np.cos(phase)).alias("cos_ny"),
        *[pl.lit(int(i==session)).alias(f"session{i}") for i in range(4)],
        pl.col(ar.RV).log1p().alias("log_rv"),pl.col(ar.EW).log1p().alias("log_ew"),
        (pl.col("velocity_60").abs()*60).alias("distance"),
        pl.col("velocity_5").abs().alias("speed"),pl.col("acceleration_5").abs().alias("accel"))


def risk(bundle,row):
    prepared=prepare(row)
    if not prepared["distance"][0]<25:
        raise ValueError("outside quiet population")
    return float(study.score(bundle,prepared)[0])


def prefix_row(q,cut):
    """Reference replay only. Supply UTC day from first tick through cut exclusive."""
    if q["time_msc"].max()>=cut or q["time_msc"].min()//86400000!=cut//86400000:
        raise ValueError("invalid prefix")
    return eligible(q).filter(pl.col(T)==cut)


def eligible(q):
    return select_quiet(q,v.candidates(q))


def select_quiet(q,x,earliest=0):
    t,b,a=[q[k].to_numpy() for k in ("time_msc","bid","ask")]
    grid,_,seg=d.core.dense_shocks(t,b,a)
    mid=(b+a)/2
    valid=np.isfinite(mid)&(b>0)&(a>=b)
    u=t[valid]
    p=mid[valid]
    def displacement(at):
        return p[u.searchsorted(at)-1]-p[u.searchsorted(at-60000)-1]
    delta=displacement(grid)
    starts=grid[(np.abs(delta)>=40)&(np.abs(displacement(grid-1000))<40)]
    s=x[T].to_numpy()
    i=grid.searchsorted(s)
    ok=np.zeros(len(s),bool)
    ids=np.flatnonzero((i>=60)&(i<len(grid)))
    k=i[ids]
    ok[ids]=(grid[k]==s[ids])&(seg[k]==seg[k-60])&(np.abs(delta[k])<40)&(
        starts.searchsorted(s[ids],"right")==starts.searchsorted(s[ids]-60000,"right"))
    quiet=x.filter((s>=earliest)&ok&(np.abs(x["velocity_60"].to_numpy()*60)<25))
    chosen=ar.spaced(quiet[T].to_numpy(),np.ones(len(quiet),bool),62)
    return quiet.filter(chosen)


def replay():
    model=load()
    reference=pl.read_parquet(ROOT/"predictions_09.parquet")
    rows=[]
    for day in sorted(set(reference[T].to_numpy()//86400000)):
        date=str(pd.Timestamp(day,unit="D",tz="UTC").date())
        block=reference.filter(pl.col(T)//86400000==day)
        cut=int(block[T][len(block)//2])
        q=pl.read_parquet(diag.build.path_for(date),columns=["time_msc","bid","ask"]).filter(
            pl.col("time_msc")<cut).sort("time_msc",maintain_order=True)
        row=prefix_row(q,cut)
        start=time.perf_counter()
        score=risk(model,row)
        ms=1000*(time.perf_counter()-start)
        expected=float(block["Clock"][len(block)//2])
        if not np.isclose(score,expected,rtol=0,atol=1e-12):
            raise ValueError(date)
        rows.append(dict(date=date,available_ms=cut,score=score,reference=expected,score_ms=ms))
    out=ROOT/("prefix_"+uuid.uuid4().hex+".csv")
    d.atomic(out,pl.DataFrame(rows))
    print(out,len(rows))


if __name__=="__main__":
    replay()


