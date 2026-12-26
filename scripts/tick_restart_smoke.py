"""Two-process checkpoint smoke test on September 1, rebuilding the UTC day."""
import sqlite3,subprocess
from liquidity_ticks import sh,li,diag,pl,np,T,v,d,uuid,Path,sys,process,START


def phase(out,second):
    f,_,stats=process("2026-09-01",li.load())
    items=sh.events(f,False)
    key=stats["sha"]+li.DIGEST+v.sha(Path(__file__))
    db=out/"restart.sqlite"
    if not second:
        pos=next(i+1 for i,e in enumerate(items) if e[1] and e[0]>=START+12*3600000)
        sh.chunk(db,key,items,pos)
        return
    if not db.exists():
        raise ValueError("missing checkpoint")
    sh.chunk(db,key,items,len(items))
    con=sqlite3.connect(db)
    try:
        rows=con.execute("SELECT signal,forecast FROM journal WHERE kind='signal' ORDER BY seq").fetchall()
    finally:
        con.close()
    ref=pl.read_parquet(sh.SOURCE/"predictions.parquet").filter(pl.col(T).is_between(START,START+86400000,closed="left"))
    if rows!=ref.select(T,"Nominal").rows():
        raise ValueError("restart parity")
    q=pl.read_parquet(diag.build.path_for("2026-09-01"),columns=["time_msc","bid","ask"]).sort("time_msc",maintain_order=True)
    slot=int(f[T].iloc[len(f)//2])
    g=q.filter((pl.col("time_msc")<slot-30000)|(pl.col("time_msc")>=slot+30000))
    s=li.eligible(g)[T].to_numpy()
    result=dict(matched=len(rows),gap_end=slot+30000,seconds_to_next_signal=float((s[s>slot][0]-slot-30000)/1000))
    d.atomic(out/"complete.json",result)
    print(result)


if __name__=="__main__":
    if len(sys.argv)==1:
        folder=d.R/("restart_v12d18_"+uuid.uuid4().hex)
        folder.mkdir()
        print(folder,flush=True)
        for stage in ["start","resume"]:
            subprocess.run([sys.executable,__file__,str(folder),stage],check=True)
    else:
        phase(Path(sys.argv[1]),sys.argv[2]=="resume")
