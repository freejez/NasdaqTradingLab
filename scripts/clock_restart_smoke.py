"""Resume a copy of a completed D.20 cadence smoke database in a new interpreter."""
from pathlib import Path
import sqlite3,sys
from liquidity_clock import Clock,SOURCE,d,pl,uuid


def main(source):
    out=d.R/("clock_restart_v12d20_"+uuid.uuid4().hex)
    out.mkdir()
    path=out/"restart.sqlite"
    src=sqlite3.connect(source.resolve().as_uri()+"?mode=ro",uri=True)
    dst=sqlite3.connect(path)
    src.backup(dst)
    dst.close()
    src.close()
    clock=Clock(path,"smoke")
    if len(clock.pending)!=1:
        raise ValueError("expected one pending signal")
    signal=next(iter(clock.pending))
    ref=pl.read_parquet(SOURCE/"scores_4096.parquet")
    _,_,p,end,y=ref.filter(pl.col("signal")==signal).row(0)
    if end<=clock.last:
        raise ValueError("already ended")
    original=clock.db.execute("SELECT forecast FROM signals WHERE t=?",(signal,)).fetchone()
    if original!=(p,):
        raise ValueError("signal mismatch")
    clock.observe(signal,end,end,int(y))
    clock.db.close()
    restored=Clock(path,"smoke")
    try:
        restored.observe(signal,end,end,int(y))
    except ValueError:
        pass
    else:
        raise ValueError("duplicate accepted")
    pair=restored.db.execute("SELECT s.forecast,f.truth FROM signals s JOIN feedback f USING(t) WHERE t=?",(signal,)).fetchall()
    if pair!=[(p,int(y))] or restored.pending:
        raise ValueError("journal mismatch")
    restored.db.close()
    result=dict(source=str(source),signal=signal,ending=end,forecast=p,truth=int(y),pending=0)
    d.atomic(out/"complete.json",result)
    print(out,result)


if __name__=="__main__":
    main(Path(sys.argv[1])/"smoke.sqlite")
