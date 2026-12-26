"""D.22 separate-process fault test, real September tick prefixes."""
import subprocess,sys,sqlite3
from pathlib import Path
import liquidity_durable as dr
from liquidity_durable import START,li,st,lc,pl,diag,d,v,uuid,json,time,pd,save

BEGIN=START+3*3600000
END=BEGIN+600000


def run(out,mode,phase):
    key=v.sha(out/"config.json")
    path=out/(mode+".sqlite")
    model=li.load()
    tic=time.perf_counter()
    pub=dr.Publisher(path,key,model)
    restore_ms=(time.perf_counter()-tic)*1000
    q=pl.scan_parquet(diag.build.path_for("2026-09-01")).select(st.COLS).filter(
        pl.col("time_msc")<END).collect()
    if pub.cursor<BEGIN:
        # Warm the prefix with the identical feature-only adapter as the month replay.
        pub.stream=None
        prefix=q.filter(pl.col("time_msc")<BEGIN)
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
    if phase=="resume":
        t,packet=next(dr.packets(q,pub.cursor-1000,pub.cursor))
        assert pub.step(t,packet) is None
        try:
            pub.step(t,packet+[(t-1,1.,2.)])
        except ValueError:
            pass
        else:
            raise ValueError("conflict accepted")
    reader=sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
    for t,packet in dr.packets(q,pub.cursor,END):
        score=pub.step(t,packet,crash=phase)
        if score is not None:
            row=reader.execute("SELECT forecast FROM signals WHERE t=?",(t,)).fetchone()
            if row!=(score,) or reader.execute("SELECT 1 FROM feedback WHERE t=?",(t,)).fetchone():
                raise ValueError("visibility")
    pub.commit()
    pub.db.close()
    reader.close()
    save(out,mode+".csv",pd.DataFrame(pub.timings))
    return restore_ms


def main():
    if len(sys.argv)>1:
        run(Path(sys.argv[1]),"crash",sys.argv[2])
        return
    out=d.R/("durable_smoke_v12d22_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    d.atomic(out/"config.json",dict(begin=BEGIN,end=END,code=v.sha(Path(__file__)),settings=dr.configuration()))
    run(out,"control","none")
    def journal(mode,table):
        db=sqlite3.connect((out/(mode+".sqlite")).resolve().as_uri()+"?mode=ro",uri=True)
        try:
            return db.execute("SELECT * FROM "+table+" ORDER BY 1").fetchall()
        finally:
            db.close()
    signals=journal("control","signals")
    first=next(row[0] for row in signals if row[0]>BEGIN)
    for phase,code in [("before",71),("after",72)]:
        result=subprocess.run([sys.executable,__file__,str(out),phase])
        visible=any(row[0]==first for row in journal("crash","signals"))
        if result.returncode!=code or visible!=(phase=="after"):
            raise ValueError((phase,result.returncode,visible))
    ms=run(out,"crash","resume")
    for table in ["signals","feedback","receipts","checkpoint","state"]:
        if journal("control",table)!=journal("crash",table):
            raise ValueError("restart "+table)
    db=sqlite3.connect((dr.REFERENCE/"normal.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    for table,col in [("signals","t"),("feedback","receipt")]:
        expected=db.execute(f"SELECT * FROM {table} WHERE {col}<=? ORDER BY t",(END,)).fetchall()
        if expected!=journal("control",table):
            raise ValueError("reference "+table)
    db.close()
    rows=pd.read_csv(out/"control.csv")
    published=rows[rows.published]
    result=dict(restore_ms=ms,signals=len(published),median_ms=published.total_ms.median(),
        p95_ms=published.total_ms.quantile(.95),commit_ms=published.commit_ms.median(),forced_exits=2)
    d.atomic(out/"complete.json",result)
    print(result)


if __name__=="__main__":
    main()
