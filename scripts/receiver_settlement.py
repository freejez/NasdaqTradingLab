"""Read-only source snapshots, then deliver later ticks to both D.25 branches."""
import sys,sqlite3
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liquidity_receiver as r


def main(source):
    cfg=r.settings()
    if cfg!=r.json.loads((source/"config.json").read_text()) or not (source/"complete.json").exists():
        raise ValueError("incompatible source")
    out=r.d.R/("settle_v12d25_"+r.uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    path=r.diag.build.path_for("2026-09-01")
    if r.v.sha(path)!=cfg["tick_sha"]:
        raise ValueError("input")
    end=r.STOP+370000
    ticks=r.pl.scan_parquet(path).select(r.st.COLS).filter(r.pl.col("time_msc")<end).collect()
    branches=[]
    for mode in ["control","crash"]:
        src=sqlite3.connect((source/(mode+".sqlite")).resolve().as_uri()+"?mode=ro",uri=True)
        dest=out/(mode+".sqlite")
        dst=sqlite3.connect(dest)
        src.backup(dst)
        dst.close()
        src.close()
        engine=r.Persistent(dest,r.v.sha(source/"config.json"),r.BEGIN,r.li.load())
        pending=sorted(engine.pub.c.pending)
        for t,packet in r.dr.packets(ticks,r.STOP,end):
            engine.ingest(engine.seq+1,t,t,packet)
        if set(pending)&set(engine.pub.c.pending):
            raise ValueError("unresolved")
        recovered=[engine.db.execute("SELECT ending,receipt,truth FROM feedback WHERE t=?",(t,)).fetchone() for t in pending]
        branches.append([engine.db.execute("SELECT * FROM "+table+" ORDER BY 1").fetchall() for table in
                         ["signals","feedback","arrivals","delivery","receiver","state","checkpoint","alerts","receipts"]])
        engine.db.close()
    if branches[0]!=branches[1]:
        raise ValueError("recovery mismatch")
    expected=r.st.ar.rf.path_stats(*(ticks[k].to_numpy() for k in r.st.COLS),r.st.np.array(pending))
    for (ending,receipt,y),(_,row) in zip(recovered,expected.iterrows(),strict=True):
        if ending!=row.end60 or receipt!=ending+r.dr.DELAY or y!=int(row.widen>=1-1e-9):
            raise ValueError("outcome mismatch")
    r.d.atomic(out/"complete.json",dict(source=str(source),script=r.v.sha(Path(__file__)),
        end=end,settled=len(pending),widened=sum(x[2] for x in recovered)))


if __name__=="__main__":
    main(Path(sys.argv[1]))

