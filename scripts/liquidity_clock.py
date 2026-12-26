"""D.20 virtual UTC clock. No broker connection."""
import sys,sqlite3
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liquidity_stream as st
from liquidity_stream import sh,li,pl,np,pd,T,d,v,time,uuid,json,save,START,DAY,diag

PLAN=Path("docs/plans/V1.2D.20_CLOCK.md")
SOURCE=d.R/"stream_v12d19_e8dda0115c5742b9a7c10be12173696d"


class Clock:
    def __init__(self,path,key):
        self.db=sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS signals(t INTEGER PRIMARY KEY, raw REAL, forecast REAL, reason TEXT);
        CREATE TABLE IF NOT EXISTS feedback(t INTEGER PRIMARY KEY, ending INTEGER, receipt INTEGER, truth INTEGER);
        CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY, config TEXT, payload TEXT);
        """)
        self.key=key
        self.shadow=sh.Shadow()
        self.pending={}
        self.last=START-1
        self.packet=None
        self.quote=None
        self.recover=None
        self.empty=0
        self.beats=0
        self.outages=0
        row=self.db.execute("SELECT config,payload FROM state WHERE id=1").fetchone()
        if row:
            if row[0]!=key:
                self.db.close()
                raise ValueError("configuration")
            data=json.loads(row[1])
            self.shadow=sh.Shadow(data.pop("shadow"))
            for t,p,receipt,y in self.db.execute("SELECT s.t,s.raw,f.receipt,f.truth FROM signals s LEFT JOIN feedback f ON f.t=s.t WHERE s.forecast IS NOT NULL AND s.t>=? ORDER BY s.t",(self.shadow.cut-sh.W,)):
                self.shadow.history[t]=[p,receipt or 0,y]
            self.pending={int(k):a for k,a in data.pop("pending").items()}
            self.__dict__.update(data)

    def commit(self):
        data={k:a for k,a in vars(self).items() if k not in ("db","shadow")}
        data["shadow"]=json.dumps(dict(vars(self.shadow),history={}),allow_nan=False)
        self.db.execute("INSERT OR REPLACE INTO state VALUES(1,?,?)",(self.key,json.dumps(data,allow_nan=False)))
        self.db.commit()

    def beat(self,t,quote=None,raw=None,missing=False):
        packet=[t,quote,raw,missing]
        if packet==self.packet:
            return None
        if not START<=t<sh.STOP or t%1000 or t<self.last or (self.packet and t<=self.packet[0]):
            raise ValueError("late or conflicting packet")
        if quote is not None and (not t-1000<=quote<t or missing):
            raise ValueError("quote outside heartbeat")
        if raw is not None and not 0<raw<1:
            raise ValueError("score")
        if self.packet and t-self.packet[0]>1000 and t//DAY==self.packet[0]//DAY:
            raise ValueError("skipped heartbeat")
        if self.packet and t//DAY!=self.packet[0]//DAY:
            self.quote=None
            self.recover=None
        self.last=t
        self.packet=packet
        self.beats+=1
        if quote is None:
            self.empty+=1
        if missing or (self.quote is not None and (quote if quote is not None else t)-self.quote>30000):
            if self.recover is None or self.recover>0:
                self.outages+=1
            self.recover=0
            self.quote=None
            for signal in self.pending:
                if signal+62000>=t-1000:
                    self.pending[signal]=True
        if quote is not None:
            self.quote=quote
            if self.recover==0:
                self.recover=t+121000
            if self.recover and t>=self.recover:
                self.recover=None
        if raw is None:
            return None
        reason="empty" if quote is None else "warmup" if self.recover is not None else "ready"
        p=self.shadow.predict(t,raw,reason=="ready")
        self.db.execute("INSERT INTO signals VALUES(?,?,?,?)",(t,raw,p,reason))
        if p is not None:
            self.pending[t]=False
        self.commit()
        return p

    def observe(self,t,end,receipt,y):
        if t not in self.pending or receipt<self.last or not t<end<=receipt or y not in (0,1,None):
            raise ValueError("invalid feedback")
        if self.pending[t]:
            y=None
        self.shadow.observe(t,end,receipt,y)
        self.db.execute("INSERT INTO feedback VALUES(?,?,?,?)",(t,end,receipt,y))
        del self.pending[t]
        self.last=receipt
        self.commit()


def extract(engine,q,start,size):
    scores={}
    for chunk in q.iter_slices(size):
        t,_,_=st.ticks.validate(chunk,start)
        if t[0]<engine.last:
            raise ValueError("order")
        engine.last=int(t[-1])
        until=engine.last//1000*1000
        block=chunk if engine.tail is None else pl.concat([engine.tail,chunk])
        done=block.filter(pl.col("time_msc")<until)
        if len(done) and until>engine.cut:
            x=engine.candidates(done,until)
            if x is not None:
                p=li.study.score(engine.model,st.ticks.prepare(x))
                scores.update(zip(x[T].to_list(),p.tolist()))
        engine.cut=until
        engine.tail=block.filter(pl.col("time_msc")>=until-st.SPAN)
    return scores


def drive(clock,start,quotes,scores,receipts,path):
    i=0
    restarted=False
    for t in range(start+1000,start+DAY,1000):
        while i<len(receipts) and receipts[i][0]<=t:
            at,s,end,y=receipts[i]
            clock.observe(s,end,at,y)
            i+=1
        clock.beat(t,quotes.get(t),scores.get(t))
        if not restarted and clock.pending and t in scores:
            key=clock.key
            clock.db.close()
            clock=Clock(path,key)
            if t not in clock.pending:
                raise ValueError("pending lost")
            restarted=True
    del receipts[:i]
    clock.commit()
    return clock


def main():
    out=d.R/("clock_v12d20_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    start=time.monotonic()
    source=SOURCE/"scores_4096.parquet"
    other=sh.SOURCE/"predictions.parquet"
    if v.sha(other)!=json.loads((sh.SOURCE/"complete.json").read_text())["sha"]:
        raise ValueError("reference")
    ref=pl.read_parquet(source)
    delayed=pl.read_parquet(other).filter(pl.col(T)>=START)
    if not ref["signal"].equals(delayed[T]) or not ref["forecast"].equals(delayed["Nominal"]):
        raise ValueError("D.19 mismatch")
    days=json.loads((SOURCE/"config.json").read_text())["hashes"]
    d.atomic(out/"config.json",dict(source=str(source),sha=v.sha(source),days=days,plan=v.sha(PLAN),
        script=v.sha(Path(__file__)),features=li.study.FEATURES,model=li.DIGEST,threads=6,delays=[0,300000]))
    key=v.sha(out/"config.json")
    model=li.load()
    paths={k:out/f"{k}.sqlite" for k in ["Nominal","delay5"]}
    clocks={k:Clock(p,key+k) for k,p in paths.items()}
    queues={k:[] for k in clocks}
    for day,sha in sorted(days.items()):
        begin=d.stamp(day)
        if not START<=begin<sh.STOP:
            raise ValueError(day)
        path=diag.build.path_for(day)
        if v.sha(path)!=sha:
            raise ValueError(day)
        q=pl.read_parquet(path,columns=st.COLS)
        scores=extract(st.Stream(model),q,begin,4096)
        t=q["time_msc"].to_numpy()
        ends=np.r_[np.flatnonzero(np.diff(t//1000)),len(t)-1]
        quotes=dict(zip(((t[ends]//1000+1)*1000).tolist(),t[ends].tolist()))
        rows=ref.filter(pl.col("signal").is_between(begin,begin+DAY-1)).rows()
        if list(scores.items())!=[(s,p) for s,p,*_ in rows]:
            raise ValueError("raw "+day)
        for k,clock in clocks.items():
            delay=0 if k=="Nominal" else 300000
            receipts=queues[k]
            for s,_,_,end,y in rows:
                if end>0:
                    receipts.append((end+delay,s,end,int(y)))
                else:
                    receipts.append((s+62000,s,s+62000,None))
            receipts.sort()
            clocks[k]=drive(clock,begin,quotes,scores,receipts,paths[k])
        print(day,flush=True)
    for clock in clocks.values():
        clock.db.close()
    finish(out,out)
    d.atomic(out/"complete.json",dict(seconds=time.monotonic()-start))


def finish(source,out):
    """Audit closed September logs. Never advance receipt time into October."""
    config=json.loads((source/"config.json").read_text())
    path=SOURCE/"scores_4096.parquet"
    other=sh.SOURCE/"predictions.parquet"
    if v.sha(path)!=config["sha"] or v.sha(other)!=json.loads((sh.SOURCE/"complete.json").read_text())["sha"]:
        raise ValueError("archive")
    ref=pl.read_parquet(path)
    delayed=pl.read_parquet(other).filter(pl.col(T)>=START)
    results=[]
    pending=[]
    for k,delay in [("Nominal",0),("delay5",300000)]:
        db=sqlite3.connect((source/(k+".sqlite")).resolve().as_uri()+"?mode=ro",uri=True)
        try:
            if db.execute("PRAGMA integrity_check").fetchone()!=("ok",):
                raise ValueError("SQLite integrity")
            key,payload=db.execute("SELECT config,payload FROM state WHERE id=1").fetchone()
            state=json.loads(payload)
            if key!=v.sha(source/"config.json")+k or state["last"]!=sh.STOP-1000:
                raise ValueError("incomplete clock")
            frame=pd.read_sql_query("SELECT * FROM signals ORDER BY t",db)
            feedback=pd.read_sql_query("SELECT * FROM feedback ORDER BY t",db)
        finally:
            db.close()
        if not (np.array_equal(frame.t,delayed[T].to_numpy()) and np.array_equal(frame.t,ref["signal"].to_numpy())
                and np.array_equal(frame.raw,ref["raw"].to_numpy()) and np.array_equal(frame.forecast,delayed[k].to_numpy())):
            raise ValueError(k+" parity")
        end=ref["ending"].to_numpy()
        due=np.where(end>0,end+delay,frame.t.to_numpy()+62000)
        received=due<=state["last"]
        if not (np.array_equal(feedback.t,frame.t[received]) and np.array_equal(feedback.receipt,due[received])
                and np.array_equal(feedback.truth.to_numpy(dtype=float),ref["truth"].to_numpy()[received],equal_nan=True)):
            raise ValueError("feedback mismatch")
        if set(map(int,state["pending"]))!=set(frame.t[~received]):
            raise ValueError("unexpected unresolved signal")
        for idx in np.flatnonzero(~received):
            pending.append(dict(mode=k,signal=int(frame.t.iat[idx]),reason="delayed" if end[idx]>0 else "expiry"))
        loss=(frame.forecast.to_numpy()[received]-feedback.truth.to_numpy(dtype=float))**2
        results.append(dict(mode=k,n=len(frame),beats=state["beats"],empty=state["empty"],outages=state["outages"],
            pending=int((~received).sum()),scored=feedback.truth.count(),brier=np.nanmean(loss) if feedback.truth.count() else None))
    save(out,"pending.csv",pd.DataFrame(pending))
    save(out,"summary.csv",pd.DataFrame(results))


def audit(source):
    out=d.R/("clock_audit_v12d20_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    finish(source,out)
    d.atomic(out/"complete.json",dict(source=str(source),script=v.sha(Path(__file__)),config=v.sha(source/"config.json")))


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--audit":
        audit(Path(sys.argv[2]))
    else:
        main()

