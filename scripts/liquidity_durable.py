"""D.22 local publication journal with tick-derived outcomes."""
import sys,os,sqlite3,hashlib,inspect,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liquidity_recovery as recovery
from liquidity_recovery import DeferredClock,lc,st,li,sh,pl,np,pd,T,d,v,time,uuid,json,save,START,DAY,diag,DELAY

PLAN=Path("docs/plans/V1.2D.22_DURABLE.md")
REFERENCE=d.R/"recovery_v12d21_6980974621e94bcda175aef3de71ac5a"


def advance(path,packet,cut):
    """Update an open observation. A closed second excludes ticks at cut."""
    s=path["signal"]
    for t,b,a in packet:
        if t//DAY!=s//DAY:
            path["bad"]=True
            break
        if t<s+200:
            continue
        if not path["entry"]:
            if t>s+2000:
                path["bad"]=True
                break
            path["entry"]=t
        if t>path["entry"]+60000:
            break
        if path["last"] and t-path["last"]>30000:
            path["bad"]=True
        path["peak"]=max(path["peak"],a-b)
        path["last"]=t
    end=path["entry"]+60000
    if not path["entry"] and cut<=s+2000:
        return None
    if not path["bad"] and path["entry"]:
        if cut<=end:
            return None
        if end-path["last"]<=2000:
            return [end+DELAY,s,end,int(path["peak"]-path["prior"]>=1-1e-9)]
    return [s+62000,s,s+62000,None]


def new_path(t,spread):
    return dict(signal=t,prior=spread,entry=0,last=0,peak=0.,bad=False)


class Publisher:
    def __init__(self,path,key,model=None):
        self.c=DeferredClock(path,key)
        self.db=self.c.db
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS checkpoint(id INTEGER PRIMARY KEY,stamp INTEGER,digest TEXT,paths TEXT,queue TEXT,state TEXT,tail BLOB)")
        self.db.execute("CREATE TABLE IF NOT EXISTS receipts(t INTEGER PRIMARY KEY,digest TEXT)")
        self.stream=st.Stream(model) if model is not None else None
        self.paths=[]
        self.queue=[]
        self.digest=None
        self.cursor=START-1
        self.timings=[]
        row=self.db.execute("SELECT stamp,digest,paths,queue,state,tail FROM checkpoint").fetchone()
        if row:
            self.cursor,self.digest,paths,queue,state,tail=row
            self.paths=json.loads(paths)
            self.queue=json.loads(queue)
            if (state is None)!=(model is None):
                self.db.close()
                raise ValueError("adapter mismatch")
            if self.stream:
                self.stream.restore(state,tail)
        self.check()

    def check(self):
        ids=[p["signal"] for p in self.paths]+[r[1] for r in self.queue]
        if len(set(ids))!=len(ids) or set(ids)!=set(self.c.pending):
            raise ValueError("pending mismatch")

    def commit(self,crash=None):
        self.check()
        self.db.execute("BEGIN IMMEDIATE") if not self.db.in_transaction else None
        old=self.db.execute("SELECT stamp FROM checkpoint").fetchone()
        if (old[0] if old else START-1)!=self.cursor:
            self.db.rollback()
            raise ValueError("stale writer")
        state,tail=self.stream.snapshot() if self.stream else (None,None)
        self.db.execute("INSERT OR REPLACE INTO checkpoint VALUES(1,?,?,?,?,?,?)",
            (self.c.last,self.digest,json.dumps(self.paths),json.dumps(self.queue),state,tail))
        if crash=="before":
            os._exit(71)
        lc.Clock.commit(self.c)
        self.cursor=self.c.last
        if crash=="after":
            os._exit(72)

    def feature(self,cut,packet):
        engine=self.stream
        if engine.cut//DAY!=cut//DAY:
            self.stream=engine=st.Stream(engine.model)
        raw=None
        if packet:
            q=pl.DataFrame(packet,schema=st.COLS,orient="row")
            if engine.tail is not None:
                q=pl.concat([engine.tail,q])
            x=engine.candidates(q,cut)
            if x is not None:
                if x[T].to_list()!=[cut]:
                    raise ValueError("feature stamp")
                raw=li.risk(engine.model,x)
            engine.tail=q.filter(pl.col("time_msc")>=cut-st.SPAN)
            if len(engine.tail)>st.LIMIT:
                raise ValueError("tick cap")
            engine.last=packet[-1][0]
        engine.cut=cut
        return raw

    def step(self,cut,packet,raw=None,crash=None):
        tic=time.perf_counter()
        if self.stream and raw is not None:
            raise ValueError("external score")
        if not START<=cut<sh.STOP or cut%1000:
            raise ValueError("time")
        digest=hashlib.sha256(repr((cut,packet,raw)).encode()).hexdigest()
        if cut<=self.c.last:
            if cut==self.c.last and digest==self.digest:
                return None
            if self.db.execute("SELECT 1 FROM receipts WHERE t=? AND digest=?",(cut,digest)).fetchone():
                return None
            raise ValueError("late or conflicting packet")
        if self.c.packet and cut-self.c.packet[0]!=1000 and cut//DAY==self.c.packet[0]//DAY:
            raise ValueError("missing heartbeat")
        previous=cut-1000
        for t,b,a in packet:
            if not previous<=t<cut or not 0<b<=a<float("inf"):
                raise ValueError("tick")
            previous=t
        if raw is not None and not 0<raw<1:
            raise ValueError("probability")
        if self.stream:
            raw=self.feature(cut,packet)
        remaining=[]
        for path in self.paths:
            item=advance(path,packet,cut)
            if item is None:
                remaining.append(path)
            else:
                self.queue.append(item)
        self.paths=remaining
        self.queue.sort()
        due=bool(self.queue and self.queue[0][0]<=cut)
        while self.queue and self.queue[0][0]<=cut:
            at,s,end,y=self.queue.pop(0)
            self.c.observe(s,end,at,y)
        quote=packet[-1][0] if packet else None
        score=self.c.beat(cut,quote,raw)
        self.digest=digest
        if score is not None:
            self.paths.append(new_path(cut,packet[-1][2]-packet[-1][1]))
        if raw is not None or due:
            before=time.perf_counter()
            self.db.execute("INSERT INTO receipts VALUES(?,?)",(cut,digest))
            self.commit(crash if score is not None else None)
            now=time.perf_counter()
            self.timings.append(dict(t=cut,published=score is not None,commit_ms=1000*(now-before),total_ms=1000*(now-tic)))
        return score


def packets(q,begin,stop):
    t=q["time_msc"].to_numpy()
    pos=int(t.searchsorted(begin))
    ticks=q.rows()
    cuts=np.arange(begin+1000,stop+1,1000)
    for cut,j in zip(cuts,t.searchsorted(cuts)):
        yield int(cut),ticks[pos:j]
        pos=j


def configuration():
    return dict(days=json.loads((lc.SOURCE/"config.json").read_text())["hashes"],delay=DELAY,
        model=li.DIGEST,threads=6,features=li.study.FEATURES,plan=v.sha(PLAN),
        scripts=[v.sha(Path(inspect.getfile(m))) for m in (sys.modules[__name__],lc,st,li,sh,v,v.features,recovery)])


def compare(db):
    ref=sqlite3.connect((REFERENCE/"normal.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    try:
        for name in ("signals","feedback"):
            rows=db.execute("SELECT * FROM "+name+" ORDER BY t").fetchall()
            target=ref.execute("SELECT * FROM "+name+" ORDER BY t").fetchall()
            if rows!=target:
                raise ValueError((name,len(rows),len(target),next(((x,y) for x,y in zip(rows,target) if x!=y),None)))
    finally:
        ref.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    out=args.resume or d.R/("durable_v12d22_"+uuid.uuid4().hex)
    print(out,flush=True)
    cfg=configuration()
    if args.resume:
        if (out/"complete.json").exists() or json.loads((out/"config.json").read_text())!=cfg:
            raise ValueError("completed or incompatible")
    else:
        out.mkdir()
        d.atomic(out/"config.json",cfg)
    start=time.monotonic()
    cpu=time.process_time()
    pub=Publisher(out/"journal.sqlite",v.sha(out/"config.json"))
    model=li.load()
    for day,sha in cfg["days"].items():
        begin=d.stamp(day)
        stop=begin+DAY-1000
        if not START<=begin<sh.STOP:
            raise ValueError("scope")
        if pub.cursor>=stop:
            continue
        path=diag.build.path_for(day)
        if v.sha(path)!=sha:
            raise ValueError("input")
        q=pl.read_parquet(path,columns=st.COLS)
        scores=lc.extract(st.Stream(model),q,begin,4096)
        for t,packet in packets(q,max(begin,pub.cursor),stop):
            pub.step(t,packet,scores.get(t))
        pub.commit()
        print(day,len(pub.timings),flush=True)
    compare(pub.db)
    if pub.db.execute("PRAGMA integrity_check").fetchone()!=("ok",):
        raise ValueError("integrity")
    n=pub.db.execute("SELECT count(*) FROM signals").fetchone()[0]
    pub.db.close()
    if pub.timings:
        save(out,"timings_"+uuid.uuid4().hex+".csv",pd.DataFrame(pub.timings))
    d.atomic(out/"complete.json",dict(signals=n,pending=len(pub.c.pending),
        seconds=time.monotonic()-start,cpu_s=time.process_time()-cpu,peak_mb=st.ticks.peak_mb()))


if __name__=="__main__":
    main()
