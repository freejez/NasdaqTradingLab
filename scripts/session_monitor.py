"""Read-only operational audit of D.23 replay, schedules are descriptive."""
import sys,sqlite3
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liquidity_session as session
from liquidity_session import BEGIN,END,pl,np,pd,li,save,d,v,json,diag,uuid

HOLIDAY="2026-09-07"
NOTICE="https://www.nasdaqtrader.com/TraderNews.aspx?id=ETS2026-47"


def silences(days):
    rows=[]
    for day,sha in days.items():
        if not day.startswith("2026-09-"):
            raise ValueError(day)
        path=diag.build.path_for(day)
        if v.sha(path)!=sha:
            raise ValueError("input changed")
        times=pl.read_parquet(path,columns=["time_msc"])["time_msc"].to_numpy()
        if np.any(np.diff(times)<0) or not len(times):
            raise ValueError("tick order")
        ends=np.r_[times[1:],d.stamp(day)+86400000]
        for i in np.flatnonzero(ends-times>30000):
            rows.append(dict(day=day,last_ms=times[i],next_or_boundary_ms=ends[i],
                seconds=(ends[i]-times[i])/1000,day_end=i==len(times)-1,
                cash_holiday=day==HOLIDAY,cfd_status="unconfirmed"))
    return pd.DataFrame(rows)


def near_event(cuts,dates):
    if not len(dates):
        return np.zeros(len(cuts),bool)
    return np.any(np.abs(cuts[:,None]-dates[None,:])<=900000,axis=1)


def queue_depth(lag,ticks):
    # At scheduled close of packet i, count earlier packets still outstanding,
    # including in-flight processing or missing delivery, not packet i.
    deadlines=1000.*np.arange(len(lag))
    done=deadlines+lag
    if np.any(np.diff(done)<0) or np.any(lag<0):
        raise ValueError("invalid completion times")
    prior=np.minimum(np.arange(len(lag)),done.searchsorted(deadlines,side="right"))
    counts=np.r_[0,np.cumsum(ticks)]
    return np.arange(len(lag))-prior,counts[:-1]-counts[prior]


def main(source):
    cfg=json.loads((source/"config.json").read_text())
    if not (source/"complete.json").exists() or cfg["begin"]!=BEGIN or cfg["end"]!=END:
        raise ValueError("session required")
    f=pd.DataFrame(pl.read_parquet(source/"seconds.parquet").to_dict(as_series=False))
    if not np.array_equal(f.cut,np.arange(BEGIN+1000,END+1,1000)):
        raise ValueError("grid")
    path=source/"session.sqlite"
    db=sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
    ref=sqlite3.connect((session.dr.REFERENCE/"normal.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    for table,col in [("signals","t"),("feedback","receipt")]:
        sql=f"SELECT * FROM {table} WHERE {col}>? AND {col}<=? ORDER BY t"
        rows=db.execute(sql,(BEGIN,END)).fetchall()
        if rows!=ref.execute(sql,(BEGIN,END)).fetchall():
            raise ValueError("parity")
    db.close()
    ref.close()
    calendar=li.study.schedule()
    events=calendar[calendar.cluster_ms.between(BEGIN,END)]
    f["near"]=near_event(f.cut.to_numpy(),calendar[calendar.cluster_ms.between(BEGIN-900000,END+900000)].cluster_ms.to_numpy())
    f["published"]=f.score.notna()
    f["period"]=(f.cut-BEGIN-1)//1800000
    out=d.R/("monitor_v12d23_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    rows=[]
    for name in ["lag","stress"]:
        lag=f[name].to_numpy()
        packets,ticks=queue_depth(lag,f.ticks.to_numpy())
        rows.append(dict(mode=name,late=int((lag>1000).sum()),max_ms=lag.max(),p99_ms=np.quantile(lag,.99),
            peak_earlier_packets=packets.max(),peak_earlier_ticks=ticks.max(),drain_ms=lag[-1]))
    save(out,"queues.csv",pd.DataFrame(rows))
    save(out,"events.csv",events)
    save(out,"silences.csv",silences(cfg["settings"]["days"]))
    for col in ["near","published","period"]:
        tab=f.groupby(col).agg(beats=("cut","size"),empty=("ticks",lambda x:(x==0).sum()),
            ticks=("ticks","sum"),signals=("published","sum"),median_ms=("ms","median"),
            p95_ms=("ms",lambda x:x.quantile(.95)),maximum_ms=("ms","max")).reset_index()
        save(out,col+".csv",tab)
    d.atomic(out/"complete.json",dict(source=str(source),script=v.sha(Path(__file__)),
        notice=NOTICE,schedule=str(li.study.prev.DATA/"schedule.csv"),count=len(events),
        session_sha=v.sha(source/"seconds.parquet")))


if __name__=="__main__":
    main(Path(sys.argv[1]))
