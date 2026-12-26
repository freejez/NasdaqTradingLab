"""D.23 one-second session, local only."""
import sys,ctypes,sqlite3
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liquidity_durable as dr
from liquidity_durable import START,li,st,lc,pl,np,diag,d,v,uuid,json,time,pd,save

BEGIN=START+48600000
END=START+72000000
PLAN=Path("docs/plans/V1.2D.23_SESSION.md")


def rss():
    from ctypes import wintypes as w
    class Counters(ctypes.Structure):
        _fields_=[("cb",w.DWORD),("faults",w.DWORD),("peak",ctypes.c_size_t),
                  ("working",ctypes.c_size_t),("other",ctypes.c_size_t*6)]
    c=Counters()
    c.cb=ctypes.sizeof(c)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(w.HANDLE(-1),ctypes.byref(c),c.cb):
        raise OSError("memory")
    return c.working/2**20


def warm(pub,model,q):
    prefix=q.filter(pl.col("time_msc")<BEGIN)
    pub.stream=None
    raw=lc.extract(st.Stream(model),prefix,START,4096)
    for t,packet in dr.packets(prefix,START,BEGIN):
        pub.step(t,packet,raw.get(t))
    engine=st.Stream(model)
    engine.candidates(prefix,BEGIN)
    engine.tail=prefix.filter(pl.col("time_msc")>=BEGIN-st.SPAN)
    engine.cut=BEGIN
    engine.last=int(prefix["time_msc"][-1])
    pub.stream=engine
    pub.commit()
    pub.timings.clear()


def backlog(ms,delay):
    deadlines=np.arange(len(ms))*1000.
    done=0.
    lag=[]
    for scheduled,cost,late in zip(deadlines,ms,delay,strict=True):
        done=max(done,scheduled+late)+cost
        lag.append(done-scheduled)
    return np.array(lag)


def verify(pub):
    ref=sqlite3.connect((dr.REFERENCE/"normal.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    for table,key in [("signals","t"),("feedback","receipt")]:
        expected=ref.execute(f"SELECT * FROM {table} WHERE {key}<=? ORDER BY t",(END,)).fetchall()
        actual=pub.db.execute(f"SELECT * FROM {table} ORDER BY t").fetchall()
        if actual!=expected:
            raise ValueError((table,len(actual),len(expected),next(((x,y) for x,y in zip(actual,expected) if x!=y),None)))
    ref.close()
    if pub.db.execute("PRAGMA integrity_check").fetchone()!=("ok",):
        raise ValueError("integrity")


def main():
    out=d.R/("session_v12d23_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    cfg=dr.configuration()
    path=diag.build.path_for("2026-09-01")
    if v.sha(path)!=cfg["days"]["2026-09-01"]:
        raise ValueError("ticks")
    d.atomic(out/"config.json",dict(settings=cfg,script=v.sha(Path(__file__)),plan=v.sha(PLAN),begin=BEGIN,end=END))
    key=v.sha(out/"config.json")
    model=li.load()
    db=out/"session.sqlite"
    pub=dr.Publisher(db,key,model)
    q=pl.scan_parquet(path).select(st.COLS).filter(pl.col("time_msc")<END).collect()
    warm(pub,model,q)
    rows=[]
    samples=[]
    now=time.perf_counter
    cpu=time.process_time()
    start=now()
    first=rss()
    for cut,packet in dr.packets(q,BEGIN,END):
        tic=now()
        score=pub.step(cut,packet)
        elapsed=(now()-tic)*1000
        extra=0.
        if cut==(BEGIN+END)//2:
            tick=now()
            pub.commit()
            pub.db.close()
            load=now()
            pub=dr.Publisher(db,key,model)
            restore=(now()-load)*1000
            if pub.step(cut,packet) is not None:
                raise ValueError("duplicate")
            for old,bad in [(cut,packet+[(cut-1,1.,2.)]),(cut-2000,[(cut-2001,1.,2.)])]:
                try:
                    pub.step(old,bad)
                except ValueError:
                    continue
                raise ValueError("late packet accepted")
            extra=(now()-tick)*1000
        rows.append((cut,len(packet),elapsed,extra,score,len(pub.stream.tail),len(pub.c.pending)))
        if cut%60000==0:
            samples.append((cut,rss(),time.process_time()-cpu,now()-start))
        if cut%1800000==0:
            print(cut,len(rows),round(now()-start,1),flush=True)
            save(out,"progress.csv",pd.DataFrame(samples,columns=["cut","rss","cpu","wall"]))
    wall=now()-start
    cpu=time.process_time()-cpu
    pub.commit()
    f=pd.DataFrame(rows,columns=["cut","ticks","ms","restart","score","tail","pending"])
    cost=f.ms.to_numpy()+f.restart.to_numpy()
    f["lag"]=backlog(cost,np.zeros(len(f)))
    f["stress"]=backlog(cost,np.where(np.arange(len(f))%1800==1799,3000.,0.))
    save(out,"seconds.parquet",f)
    verify(pub)
    pub.db.close()
    d.atomic(out/"complete.json",dict(seconds=wall,cpu=cpu,rss_initial=first,peak=st.ticks.peak_mb(),
        restore_ms=restore,beats=len(f),signals=int(f.score.count()),ticks=int(f.ticks.sum()),tail=int(f["tail"].max())))
    

if __name__=="__main__":
    main()
