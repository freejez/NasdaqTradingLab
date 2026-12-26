"""D.21 transactional offline replay and process-crash drill."""
import sys,os,sqlite3,subprocess,inspect,heapq,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liquidity_clock as lc
from liquidity_clock import st,li,sh,pl,np,pd,T,d,v,time,uuid,json,save,START,DAY,diag

PLAN=Path("docs/plans/V1.2D.21_RECOVERY.md")
BLOCK=900000
GAP=START+14*3600000+20000
RETURN=GAP+1800000
DELAY=300000
CRASHES=[(54,"before"),(54,"after"),(56,"before"),(56,"after"),(95,"after")]


class DeferredClock(lc.Clock):
    def commit(self):
        # The owner commits the event journal together with the tick cursor.
        pass


class Recovery:
    def __init__(self,path,key,model):
        self.clock=DeferredClock(path,key)
        self.db=self.clock.db
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS cursor(id INTEGER PRIMARY KEY,
            block INTEGER, pos INTEGER, stream TEXT, tail BLOB, schedule TEXT, ready INTEGER)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS audit(block INTEGER PRIMARY KEY,
            cut INTEGER, ticks INTEGER, dropped INTEGER, suppressed INTEGER, pending INTEGER)""")
        self.stream=st.Stream(model)
        self.block=self.pos=self.ready=0
        self.queue=[]
        row=self.db.execute("SELECT block,pos,stream,tail,schedule,ready FROM cursor WHERE id=1").fetchone()
        if row:
            self.block,self.pos,state,blob,schedule,self.ready=row
            self.stream.restore(state,blob)
            self.queue=json.loads(schedule)
        try:
            self.check()
            if self.db.execute("SELECT count(*) FROM audit").fetchone()[0]!=self.block:
                raise ValueError("cursor mismatch")
        except Exception:
            self.db.close()
            raise

    def check(self):
        scheduled=[x[1] for x in self.queue]
        if len(set(scheduled))!=len(scheduled) or set(scheduled)!=set(self.clock.pending):
            raise ValueError("schedule mismatch")
        if any(at<=self.clock.last or at<end or end<=s for at,s,end in self.queue):
            raise ValueError("receipt ordering")

    def persist(self,pos,cut,n,dropped,suppressed,crash=None):
        self.check()
        self.db.execute("INSERT INTO audit VALUES(?,?,?,?,?,?)",
                        (self.block,cut,n,dropped,suppressed,len(self.queue)))
        self.db.execute("INSERT OR REPLACE INTO cursor VALUES(1,?,?,?,?,?,?)",
            (self.block+1,pos,*self.stream.snapshot(),json.dumps(self.queue),self.ready))
        if crash==(self.block,"before"):
            os._exit(71)
        lc.Clock.commit(self.clock)
        if crash==(self.block,"after"):
            os._exit(72)
        self.pos=pos
        self.block+=1

    def step(self,chunk,start,cut,labels,fault=False,crash=None):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            previous=self.db.execute("SELECT block FROM cursor WHERE id=1").fetchone()
            if (previous[0] if previous else 0)!=self.block:
                raise ValueError("stale writer")
            self._advance(chunk,start,cut,labels,fault,crash)
        except Exception:
            self.db.rollback()
            self.db.close()
            raise

    def _advance(self,chunk,start,cut,labels,fault,crash):
        left=start+(self.block%96)*BLOCK
        if cut!=left+BLOCK or not START<=start<sh.STOP or (self.block and left!=self.stream.cut and self.pos):
            raise ValueError("window")
        n=len(chunk)
        final=cut==start+DAY
        if n:
            t,_,_=st.ticks.validate(chunk,start)
            if t[0]<left or t[-1]>=cut:
                raise ValueError("tick cursor")
        if fault:
            chunk=chunk.filter((pl.col("time_msc")<GAP)|(pl.col("time_msc")>=RETURN))
        dropped=n-len(chunk)
        t=chunk["time_msc"].to_numpy()
        quotes={}
        scores={}
        if len(t):
            ends=np.r_[np.flatnonzero(np.diff(t//1000)),len(t)-1]
            quotes=dict(zip(((t[ends]//1000+1)*1000).tolist(),t[ends].tolist()))
            if fault and left<=RETURN<cut:
                fresh=t[t>=RETURN]
                if not len(fresh):
                    raise ValueError("no returning feed")
                self.ready=int(fresh[0])+st.SPAN
            q=chunk if self.stream.tail is None else pl.concat([self.stream.tail,chunk])
            x=self.stream.candidates(q,cut)
            if x is not None:
                p=li.study.score(self.stream.model,st.ticks.prepare(x))
                scores=dict(zip(x[T].to_list(),p.tolist()))
            self.stream.last=int(t[-1])
            self.stream.tail=q
        self.stream.cut=cut
        if self.stream.tail is not None:
            self.stream.tail=self.stream.tail.filter(pl.col("time_msc")>=cut-st.SPAN)
            if len(self.stream.tail)>st.LIMIT:
                raise ValueError("tick cap")
        suppressed=0
        for stamp in range(left+1000,min(cut+1,start+DAY),1000):
            while self.queue and self.queue[0][0]<=stamp:
                at,s,end=heapq.heappop(self.queue)
                self.clock.observe(s,end,at,labels.truth(s))
            if fault and stamp==GAP+1000:
                self.ready=RETURN+st.SPAN
            raw=scores.get(stamp)
            if raw is not None and stamp<self.ready:
                suppressed+=1
                raw=None
            missing=fault and GAP<stamp<=RETURN
            p=self.clock.beat(stamp,quotes.get(stamp),raw,missing)
            if p is not None:
                end=labels.end(stamp)
                at=end+DELAY if end>0 else stamp+62000
                heapq.heappush(self.queue,[at,stamp,end if end>0 else at])
        if final:
            self.stream=st.Stream(self.stream.model)
            self.ready=0
        self.persist(0 if final else self.pos+n,cut,n,dropped,suppressed,crash)


class Labels:
    """External simulation fixture. No truth values in persisted queue."""
    def __init__(self,ref):
        self.data={s:(end,None if end<0 else int(y)) for s,end,y in ref.select("signal","ending","truth").rows()}

    def end(self,s):
        return self.data[s][0]

    def truth(self,s):
        return self.data[s][1]


def config():
    source=json.loads((lc.SOURCE/"config.json").read_text())
    return dict(days=source["days"],hashes=source["hashes"],model=li.DIGEST,features=li.study.FEATURES,
        threads=6,delay=DELAY,block=BLOCK,gap=[GAP,RETURN],plan=v.sha(PLAN),crashes=[list(x) for x in CRASHES],
        inputs=[v.sha(lc.SOURCE/"scores_4096.parquet"),v.sha(sh.SOURCE/"predictions.parquet")],
        scripts=[v.sha(Path(inspect.getfile(m))) for m in (sys.modules[__name__],lc,st,li,sh,v,v.features,st.ticks)])


def run(out,mode,crash=None):
    cfg=config()
    if cfg!=json.loads((out/"config.json").read_text()):
        raise ValueError("configuration changed")
    fault=mode!="normal"
    days=cfg["days"][:2] if fault else cfg["days"]
    labels=Labels(pl.read_parquet(lc.SOURCE/"scores_4096.parquet"))
    engine=Recovery(out/(mode+".sqlite"),v.sha(out/"config.json")+mode,li.load())
    try:
        for i in range(engine.block//96,len(days)):
            day=days[i]
            start=d.stamp(day)
            if not START<=start<sh.STOP:
                raise ValueError(day)
            path=diag.build.path_for(day)
            if v.sha(path)!=cfg["hashes"][day]:
                raise ValueError("ticks changed")
            source=pl.scan_parquet(path).select(st.COLS)
            base=engine.pos
            q=source.slice(base).collect()
            ts=q["time_msc"].to_numpy()
            if fault and i==0:
                # The offline evaluator alone reads future ticks to label changed signals.
                full=source.collect() if base else q
                clean=full.filter((pl.col("time_msc")<GAP)|(pl.col("time_msc")>=RETURN))
                ids=li.eligible(clean)[T].to_numpy()
                paths=st.ar.rf.path_stats(*(clean[k].to_numpy() for k in st.COLS),ids)
                for s,e,w in zip(ids,paths.end60,paths.widen):
                    labels.data[int(s)]=(int(e),int(w>=1-1e-9) if e>0 else None)
            for k in range(engine.block%96,96):
                cut=start+(k+1)*BLOCK
                a=engine.pos-base
                b=int(ts.searchsorted(cut))
                engine.step(q.slice(a,b-a),start,cut,labels,fault,crash)
            print(mode,day,engine.block,flush=True)
    finally:
        engine.db.close()


def audit(out):
    def read(mode):
        db=sqlite3.connect(out/(mode+".sqlite"))
        try:
            if db.execute("PRAGMA integrity_check").fetchone()!=("ok",):
                raise ValueError("integrity")
            tables=[db.execute("SELECT * FROM "+name+" ORDER BY 1").fetchall() for name in
                    ["signals","feedback","audit","cursor"]]
            state=json.loads(db.execute("SELECT payload FROM state").fetchone()[0])
            state.pop("key")
            return tables,state
        finally:
            db.close()
    control=read("control")
    if control!=read("crash"):
        raise ValueError("recovery divergence")
    normal=read("normal")
    ref=pl.read_parquet(sh.SOURCE/"predictions.parquet").filter(pl.col(T)>=START)
    if [r[:3] for r in normal[0][0]]!=ref.select(T,"Clock","delay5").rows():
        raise ValueError("D.15 parity")
    if [r for r in normal[0][0] if r[0]<=GAP]!=[r for r in control[0][0] if r[0]<=GAP]:
        raise ValueError("outage changed pre-gap signals")
    if not any(t<GAP<end and y is None for t,end,_,y in control[0][1]):
        raise ValueError("missing invalidation")
    rows=[]
    for mode,(tables,state) in [("normal",normal),("outage",control)]:
        signals,feedback,blocks,cursor=tables
        emitted={r[0] for r in signals if r[2] is not None}
        received={r[0] for r in feedback}
        pending=set(map(int,state["pending"]))
        if received&pending or received|pending!=emitted:
            raise ValueError("lost signals")
        if mode=="outage" and any(GAP<s<RETURN+st.SPAN for s in emitted):
            raise ValueError("early recovery")
        rows.append(dict(mode=mode,blocks=len(blocks),ticks=sum(b[2] for b in blocks),dropped=sum(b[3] for b in blocks),
            suppressed=sum(b[4] for b in blocks),published=len(emitted),feedback=len(received),pending=len(pending),
            scored=sum(r[3] is not None for r in feedback),next_after_gap_s=(min(s for s in emitted if s>RETURN)-RETURN)/1000))
    save(out,"summary.csv",pd.DataFrame(rows))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--child",type=int)
    args=parser.parse_args()
    out=args.resume or d.R/("recovery_v12d21_"+uuid.uuid4().hex)
    if (out/"complete.json").exists():
        raise ValueError("already complete")
    if args.child is not None:
        run(out,"crash",CRASHES[args.child])
        return
    start=time.monotonic()
    if not args.resume:
        out.mkdir()
        d.atomic(out/"config.json",config())
    print(out,flush=True)
    run(out,"normal")
    run(out,"control")
    for i,(block,phase) in enumerate(CRASHES):
        marker=out/f"crash_{i}.json"
        if marker.exists():
            continue
        result=subprocess.run([sys.executable,__file__,"--resume",str(out),"--child",str(i)])
        if result.returncode!=(71 if phase=="before" else 72):
            raise ValueError("unexpected child exit")
        with sqlite3.connect(out/"crash.sqlite") as db:
            cursor=db.execute("SELECT block FROM cursor").fetchone()[0]
        if cursor!=block+int(phase=="after"):
            raise ValueError("wrong checkpoint")
        d.atomic(marker,dict(block=block,phase=phase,restored=cursor,exit=result.returncode))
    run(out,"crash")
    audit(out)
    d.atomic(out/"complete.json",dict(seconds_last_invocation=time.monotonic()-start,forced_exits=len(CRASHES)))


if __name__=="__main__":
    main()
