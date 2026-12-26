"""D.25 atomic delivery, expiry, observational calendar and publication replay."""
import sys,sqlite3,hashlib,subprocess,argparse,inspect
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liquidity_availability as a
from liquidity_availability import dr,st,li,pl,d,v,diag,save,uuid,lc,pd,START,DAY,json,time

PLAN=Path("docs/plans/V1.2D.25_RECEIVER.md")
EVENT=START+49500000
BEGIN=EVENT-120000
STOP=EVENT+1450000
FAULTS=[(-10,"after"),(-9,"before"),(-9,"after"),(0,"before"),(0,"after"),(180,"after")]


class AtomicGuard(a.Guard):
    def commit(self,crash=None):
        # The receiver commits once, after all packets released by one input.
        pass


class Persistent:
    def __init__(self,path,key,begin,model=None):
        self.pub=AtomicGuard(path,key,model)
        self.db=self.pub.db
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS receiver(id INTEGER PRIMARY KEY,seq INTEGER,origin INTEGER,payload TEXT,status TEXT);
        CREATE TABLE IF NOT EXISTS arrivals(seq INTEGER PRIMARY KEY,digest TEXT,arrival INTEGER,stamp INTEGER,waiting INTEGER);
        CREATE TABLE IF NOT EXISTS delivery(stamp INTEGER PRIMARY KEY,arrival INTEGER,missing INTEGER,n INTEGER,status TEXT);
        CREATE TABLE IF NOT EXISTS alerts(stamp INTEGER PRIMARY KEY,codes TEXT,status TEXT);
        """)
        self.r=a.Receiver(begin)
        self.seq=0
        self.begin=begin
        row=self.db.execute("SELECT seq,origin,payload,status FROM receiver WHERE id=1").fetchone()
        try:
            if row:
                self.seq,origin,data,self.pub.state=row
                if origin!=begin:
                    raise ValueError("origin mismatch")
                state=json.loads(data)
                state["waiting"]={int(k):[tuple(x) for x in packet] for k,packet in state["waiting"].items()}
                self.r.__dict__.update(state)
            if self.seq!=self.db.execute("SELECT coalesce(max(seq),0) FROM arrivals").fetchone()[0]:
                raise ValueError("ledger mismatch")
            self.check()
        except Exception:
            self.db.close()
            raise

    def check(self):
        r=self.r
        if r.next!=(self.pub.c.packet[0] if self.pub.c.packet else self.begin)+1000:
            raise ValueError("receiver and publisher disagree")
        if r.last-r.next>3000 or any(not r.next<t<=r.last or t%1000 for t in r.waiting):
            raise ValueError("invalid waiting state")
        self.pub.check()

    def ingest(self,seq,now,stamp=None,packet=None,alert=None,crash=None):
        content=json.dumps([now,stamp,packet,alert],allow_nan=False,separators=(",",":"))
        digest=hashlib.sha256(content.encode()).hexdigest()
        if seq<=self.seq:
            if self.db.execute("SELECT digest FROM arrivals WHERE seq=?",(seq,)).fetchone()!=(digest,):
                raise ValueError("conflicting duplicate")
            return False
        if seq!=self.seq+1 or not self.begin<=now<dr.sh.STOP or (stamp is None)!=(packet is None):
            raise ValueError("invalid arrival")
        if stamp is not None:
            if not self.begin<stamp<=now or stamp%1000:
                raise ValueError("invalid timestamp")
            prev=stamp-1000
            for t,b,ask in packet:
                if not prev<=t<stamp or not 0<b<=ask<float("inf"):
                    raise ValueError("invalid quote")
                prev=t
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row=self.db.execute("SELECT seq FROM receiver WHERE id=1").fetchone()
            if (row[0] if row else 0)!=self.seq:
                raise ValueError("stale writer")
            released=self.r.expire(now) if stamp is None else self.r.receive(now,stamp,packet)
            for t,batch in released:
                self.pub.timed(t,batch)
                self.db.execute("INSERT INTO delivery VALUES(?,?,?,?,?)",
                    (t,now,int(batch is None),len(batch or []),self.pub.state))
            if alert:
                self.db.execute("INSERT INTO alerts VALUES(?,?,?)",(now,alert,self.pub.state))
            self.check()
            self.db.execute("INSERT INTO arrivals VALUES(?,?,?,?,?)",(seq,digest,now,stamp,len(self.r.waiting)))
            self.db.execute("INSERT OR REPLACE INTO receiver VALUES(1,?,?,?,?)",
                (seq,self.begin,json.dumps(vars(self.r),allow_nan=False),self.pub.state))
            dr.Publisher.commit(self.pub,crash)
            self.seq=seq
            return True
        except Exception:
            self.db.rollback()
            self.db.close()
            raise


def settings():
    return dict(model=li.DIGEST,threads=6,plan=v.sha(PLAN),features=li.study.FEATURES,
        start=BEGIN,stop=STOP,faults=[list(el) for el in FAULTS],
        tick_sha=dr.configuration()["days"]["2026-09-01"],calendar=v.sha(li.study.prev.DATA/"schedule.csv"),
        scripts=[v.sha(Path(inspect.getfile(m))) for m in (sys.modules[__name__],a,a.delivery,dr,st,li,lc,dr.sh,v.features)])


def fixture(cfg):
    path=diag.build.path_for("2026-09-01")
    if v.sha(path)!=cfg["tick_sha"]:
        raise ValueError("source changed")
    schedule=li.study.schedule()
    alert=schedule.loc[schedule.cluster_ms==EVENT,"codes"].item()
    q=pl.scan_parquet(path).select(st.COLS).filter(pl.col("time_msc")<STOP).collect()
    rows=[]
    for t,p in dr.packets(q,BEGIN,STOP):
        if EVENT-5000<t<=EVENT+85000:
            rows.append((t,None,None,alert if t==EVENT else None))
            if t==EVENT:
                lost=p
        else:
            rows.append((t+3000 if t==EVENT-12000 else t,t,p,None))
    rows.append((EVENT+90001,EVENT,lost,None))
    return q,sorted(rows)


def run(out,mode,fault=None):
    cfg=settings()
    if cfg!=json.loads((out/"config.json").read_text()):
        raise ValueError("configuration")
    q,inputs=fixture(cfg)
    model=li.load()
    start=time.perf_counter()
    consumer=Persistent(out/(mode+".sqlite"),v.sha(out/"config.json"),BEGIN,model)
    print(mode,consumer.seq,len(consumer.r.waiting),round(1000*(time.perf_counter()-start),2),flush=True)
    if not consumer.seq:
        prefix=q.filter(pl.col("time_msc")<BEGIN)
        engine=consumer.pub.stream
        engine.candidates(prefix,BEGIN)
        engine.tail=prefix.filter(pl.col("time_msc")>=BEGIN-st.SPAN)
        engine.cut=BEGIN
        engine.last=int(prefix["time_msc"][-1])
        consumer.pub.c.quote=engine.last
    elif consumer.ingest(consumer.seq,*inputs[consumer.seq-1]):
        raise ValueError("ack replay")
    for seq in range(consumer.seq+1,len(inputs)+1):
        arrival=inputs[seq-1]
        phase=fault[1] if fault and arrival[0]==EVENT+1000*fault[0] else None
        consumer.ingest(seq,*arrival,crash=phase)
    consumer.db.close()


def audit(out):
    def read(mode):
        db=sqlite3.connect(out/(mode+".sqlite"))
        try:
            if db.execute("PRAGMA integrity_check").fetchone()!=("ok",):
                raise ValueError("integrity")
            return {k:db.execute("SELECT * FROM "+k+" ORDER BY 1").fetchall() for k in
                ("receiver","arrivals","delivery","alerts","signals","feedback","checkpoint","receipts","state")}
        finally:
            db.close()
    control=read("control")
    crash=read("crash")
    for k in control:
        if control[k]!=crash[k]:
            raise ValueError("restart divergence "+k)
    rows=control["delivery"]
    if [r[0] for r in rows]!=list(range(BEGIN+1000,STOP+1,1000)) or sum(r[2] for r in rows)!=90:
        raise ValueError("packet accounting")
    if len(control["alerts"])!=1 or control["alerts"][0][2]!="missing":
        raise ValueError("alert")
    signals=[r[0] for r in control["signals"]]
    if EVENT-12000 not in signals or any(EVENT-5000<s<EVENT+85000+st.SPAN for s in signals):
        raise ValueError("publication timing")
    if not any(t==EVENT-12000 and y is None for t,_,_,y in control["feedback"]):
        raise ValueError("invalidation")
    state=json.loads(control["receiver"][0][3])
    if state["waiting"] or state["rejected"]!=1:
        raise ValueError("final buffer")
    save(out,"delivery.csv",pd.DataFrame(rows,columns=["stamp","arrival","missing","ticks","status"]))
    return dict(inputs=len(control["arrivals"]),seconds=len(rows),missing=90,peak=state["peak"],
        rejected=state["rejected"],signals=len(signals),feedback=len(control["feedback"]),
        first_after_s=(min(s for s in signals if s>EVENT+85000)-EVENT-85000)/1000)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--child",type=int)
    parser.add_argument("--folder",type=Path)
    args=parser.parse_args()
    if args.child is not None:
        run(args.folder,"crash",FAULTS[args.child])
        return
    out=d.R/("receiver_v12d25_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    start=time.monotonic()
    d.atomic(out/"config.json",settings())
    run(out,"control")
    for i,(delta,phase) in enumerate(FAULTS):
        proc=subprocess.run([sys.executable,__file__,"--child",str(i),"--folder",str(out)])
        if proc.returncode!=(71 if phase=="before" else 72):
            raise RuntimeError("child exit")
        db=sqlite3.connect(out/"crash.sqlite")
        seq,state=db.execute("SELECT seq,payload FROM receiver").fetchone()
        db.close()
        state=json.loads(state)
        d.atomic(out/f"fault_{i}.json",dict(delta=delta,phase=phase,seq=seq,next=state["next"],waiting=len(state["waiting"])))
    run(out,"crash")
    result=audit(out)
    d.atomic(out/"complete.json",dict(**result,forced_exits=len(FAULTS),elapsed=time.monotonic()-start))


if __name__=="__main__":
    main()
