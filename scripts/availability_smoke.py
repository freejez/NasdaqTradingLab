"""D.24 explicit transport loss on a September 4 tick prefix."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liquidity_availability as a
from liquidity_availability import pl,st,li,d,v,diag,uuid,dr,save,pd


def main():
    out=d.R/("transport_v12d24_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    day=a.DAYS[0]
    start=d.stamp(day)+14*3600000
    loss=start+120000
    resume=loss+90000
    stop=resume+st.SPAN+180000
    cfg=dr.configuration()
    path=diag.build.path_for(day)
    if v.sha(path)!=cfg["days"][day]:
        raise ValueError(day)
    d.atomic(out/"config.json",dict(settings=cfg,start=start,loss=loss,resume=resume,stop=stop,
        script=v.sha(Path(__file__)),guard=v.sha(Path(a.__file__))))
    q=pl.scan_parquet(path).select(st.COLS).filter(pl.col("time_msc")<stop).collect()
    prefix=q.filter(pl.col("time_msc")<start)
    model=li.load()
    key=v.sha(out/"config.json")
    db=out/"guard.sqlite"
    pub=a.Guard(db,key,model)
    pub.stream.candidates(prefix,start)
    pub.stream.tail=prefix.filter(pl.col("time_msc")>=start-st.SPAN)
    pub.stream.cut=start
    pub.stream.last=int(prefix["time_msc"][-1])
    pub.c.quote=pub.stream.last
    receiver=a.Receiver(start)
    missing=dropped=processed=0
    states=[]
    held=[]
    delayed=None
    for t,packet in dr.packets(q,start,stop):
        if loss<t<=resume:
            dropped+=len(packet)
            if packet and delayed is None:
                delayed=(t,packet)
            released=receiver.expire(t)
        else:
            released=receiver.receive(t,t,packet)
        for stamp,batch in released:
            missing+=batch is None
            processed+=1
            pub.timed(stamp,batch)
            if stamp==loss+30000:
                pub.commit()
                states.extend(pub.transitions)
                held.extend(pub.suppressed)
                pub.db.close()
                pub=a.Guard(db,key,model)
                if pub.c.rebuild!=0:
                    raise ValueError("lost recovery state")
        if t==resume+5000:
            if receiver.receive(t,*delayed):
                raise ValueError("stale packet accepted")
    pub.commit()
    states.extend(pub.transitions)
    held.extend(pub.suppressed)
    signals=[row[0] for row in pub.db.execute("SELECT t FROM signals WHERE forecast IS NOT NULL ORDER BY t")]
    first=int(q.filter(pl.col("time_msc")>=resume)["time_msc"][0])
    if missing!=90 or processed!=(stop-start)//1000 or receiver.rejected!=1:
        raise ValueError("delivery accounting")
    if not any(status=="rebuilding" and ready==first+st.SPAN for _,status,ready in states):
        raise ValueError("warmup state")
    if not signals or signals[-1]<first+st.SPAN or any(loss<s<first+st.SPAN for s in signals):
        raise ValueError("recovery")
    if pub.db.execute("PRAGMA integrity_check").fetchone()[0]!="ok":
        raise ValueError("integrity")
    pub.db.close()
    save(out,"transitions.csv",pd.DataFrame(states,columns=["cut","state","ready_ms"]))
    result=dict(missing=missing,dropped_ticks=dropped,rejected=receiver.rejected,held=len(held),signals=len(signals),
        first_after_seconds=(min(s for s in signals if s>resume)-resume)/1000)
    d.atomic(out/"complete.json",result)
    print(result)


if __name__=="__main__":
    main()

