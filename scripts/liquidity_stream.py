"""D.19 bounded tick chunks with transactional restart, offline September only."""
import sys,sqlite3,io,argparse,inspect
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liquidity_ticks as ticks
from liquidity_ticks import sh,li,ar,d,v,T,pl,np,pd,time,uuid,save,json,START,DAY,diag

PLAN=Path("docs/plans/V1.2D.19_STREAM.md")
REF=d.R/"ticks_v12d18_6c34f309425a468d93d116cac39579fd"
COLS=["time_msc","bid","ask"]
LIMIT=50000
SPAN=1020000


class Stream:
    def __init__(self,model):
        self.model=model
        self.shadow=sh.Shadow()
        self.pending=None
        self.tail=None
        self.last=START-1
        self.cut=START-1
        self.next=0
        self.cool={}
        self.gaps=0

    def candidates(self,q,until):
        g=v.features(q,include_candles=False)
        ts=g[T].to_numpy()
        if np.any(g["quote_ms"].to_numpy()>=ts):
            raise ValueError("quote time")
        cols=[T,"segment"]+[f"{key}_{w}" for key in ("velocity","brownian") for w in (5,10,30,60)]
        frame=pd.DataFrame({k:g[k].to_numpy() for k in cols})
        hits=set()
        for i,*group in v.events(frame,0):
            stamp=int(ts[i])
            if not self.cut<stamp<=until:
                continue
            key=str(group)
            if stamp>=self.cool.get(key,0):
                self.cool[key]=stamp+60000
                hits.add(i)
        seg=g["segment"].to_numpy()
        ids=[i for i in sorted(hits) if v.window_indices(ts,seg,ts[i],1,60) is not None]
        if not ids:
            return None
        x=li.select_quiet(q,g[ids],self.next)
        if not len(x):
            return None
        s=x[T].to_numpy()
        args=[q[k].to_numpy() for k in COLS]
        ticks.readiness(args[0],s)
        self.next=int(s[-1])+62000
        past=v.past(*args,s)
        return x.with_columns(pl.Series(ar.RV,past[ar.RV]),pl.Series(ar.EW,past[ar.EW]))

    def consume(self,chunk,start,final=False):
        t,_,_=ticks.validate(chunk,start)
        if t[0]<self.last or t[0]<self.cut or len(t)>8192:
            raise ValueError("chunk order or size")
        self.gaps+=int((np.diff(t)>30000).sum())+int(self.tail is not None and t[0]-self.last>30000)
        self.last=int(t[-1])
        until=start+DAY if final else self.last//1000*1000
        q=chunk if self.tail is None else pl.concat([self.tail,chunk])
        done=q.filter(pl.col("time_msc")<until)
        x=self.candidates(done,until) if len(done) and until>self.cut else None
        signals=[]
        if x is not None:
            scores=li.study.score(self.model,ticks.prepare(x))
            signals=list(zip(x[T].to_list(),scores.tolist()))
        pending=[] if self.pending is None else [self.pending]
        self.pending=None
        rows=[]
        if pending or signals:
            stamps=np.array([p[0] for p in pending+signals],dtype=np.int64)
            paths=ar.rf.path_stats(*(q[k].to_numpy() for k in COLS),stamps)
            for i,s in enumerate(stamps.tolist()):
                if i<len(pending):
                    _,raw,score=pending[i]
                else:
                    raw=signals[i-len(pending)][1]
                    score=self.shadow.predict(s,raw)
                if not final and s+62000>self.last:
                    self.pending=(s,raw,score)
                    continue
                end=int(paths.end60.iat[i])
                y=int(paths.widen.iat[i]>=1-1e-9) if end>0 else None
                if end>0:
                    self.shadow.observe(s,end,end,y)
                rows.append((s,raw,score,end,y))
        self.cut=until
        self.tail=None if final else q.filter(pl.col("time_msc")>=until-SPAN)
        if self.tail is not None and len(self.tail)>LIMIT:
            raise ValueError("tick cap")
        if final:
            self.cool.clear()
            self.next=0
        return rows

    def snapshot(self):
        state={k:x for k,x in vars(self).items() if k not in ("model","shadow","tail")}
        state["shadow"]=json.dumps(vars(self.shadow),allow_nan=False)
        return json.dumps(state),None if self.tail is None else self.tail.write_ipc(None).getvalue()

    def restore(self,state,blob):
        data=json.loads(state)
        self.shadow=sh.Shadow(data.pop("shadow"))
        self.tail=None if blob is None else pl.read_ipc(io.BytesIO(blob))
        self.__dict__.update(data)


def replay(out,config,size,model,stop_after=None):
    db=sqlite3.connect(out/f"stream_{size}.sqlite")
    try:
        db.execute("CREATE TABLE IF NOT EXISTS checkpoint(id INTEGER PRIMARY KEY, config TEXT, day INTEGER, pos INTEGER, state TEXT, tail BLOB)")
        db.execute("CREATE TABLE IF NOT EXISTS scores(signal INTEGER PRIMARY KEY, raw REAL, forecast REAL, ending INTEGER, truth INTEGER)")
        db.execute("CREATE TABLE IF NOT EXISTS timings(day INTEGER,pos INTEGER,n INTEGER,retained INTEGER,ms REAL,span REAL)")
        key=json.dumps(config,sort_keys=True)
        stream=Stream(model)
        record=db.execute("SELECT config,day,pos,state,tail FROM checkpoint").fetchone()
        first,pos=0,0
        if record:
            if key!=record[0]:
                raise ValueError("incompatible resume")
            first,pos=record[1:3]
            stream.restore(*record[3:])
        for index,day in enumerate(config["days"]):
            if index<first:
                continue
            start=d.stamp(day)
            if not START<=start<sh.STOP:
                raise ValueError(day)
            path=diag.build.path_for(day)
            if v.sha(path)!=config["hashes"][day]:
                raise ValueError("source changed")
            source=pl.scan_parquet(path).select(COLS)
            count=source.select(pl.len()).collect().item()
            for chunk in source.slice(pos).collect_batches(chunk_size=size,maintain_order=True):
                tic=time.perf_counter()
                pos+=len(chunk)
                final=pos==count
                rows=stream.consume(chunk,start,final)
                elapsed=(time.perf_counter()-tic)*1000
                retained=0 if final else len(stream.tail)
                span=(chunk["time_msc"][-1]-chunk["time_msc"][0])/1000
                db.executemany("INSERT INTO scores VALUES(?,?,?,?,?)",rows)
                db.execute("INSERT INTO timings VALUES(?,?,?,?,?,?)",(index,pos,len(chunk),retained,elapsed,span))
                halt=stop_after is not None and index==0 and pos>=stop_after
                if final or halt or pos%(size*8)==0:
                    db.execute("INSERT OR REPLACE INTO checkpoint VALUES(1,?,?,?,?,?)",
                        (key,index+int(final),0 if final else pos,*stream.snapshot()))
                    db.commit()
                if halt:
                    return
            if pos!=count:
                raise ValueError("incomplete input")
            print(size,day,stream.gaps,flush=True)
            pos=0
        scores=pd.read_sql_query("SELECT * FROM scores ORDER BY signal",db)
        stats=pd.read_sql_query("SELECT * FROM timings",db)
        return scores,stats,stream.gaps
    finally:
        db.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--pause-first",action="store_true")
    args=parser.parse_args()
    start=time.monotonic()
    out=args.resume or d.R/("stream_v12d19_"+uuid.uuid4().hex)
    print(out,flush=True)
    daily=pd.read_csv(REF/"daily.csv")
    config=dict(days=daily.day.tolist(),hashes=dict(zip(daily.day,daily.sha)),model=li.DIGEST,
        scripts=[v.sha(Path(inspect.getfile(m))) for m in (sys.modules[__name__],ticks,li,sh,v,v.features)],
        plan=v.sha(PLAN),features=li.study.FEATURES,threads=6,span_ms=SPAN,cap=LIMIT,sizes=[4096,8192])
    if args.resume:
        if (out/"complete.json").exists() or json.loads((out/"config.json").read_text())!=config:
            raise ValueError("completed or incompatible")
    else:
        out.mkdir()
        d.atomic(out/"config.json",config)
    model=li.load()
    file=REF/"predictions.parquet"
    if v.sha(file)!=json.loads((REF/"complete.json").read_text())["sha"]:
        raise ValueError("reference")
    ref=pl.read_parquet(file)
    summary=[]
    for size in config["sizes"]:
        result=replay(out,config,size,model,100000 if args.pause_first else None)
        if result is None:
            return
        scores,stats,gaps=result
        for key in ["signal","truth","forecast"]:
            if not np.array_equal(scores[key],ref[key].to_numpy(),equal_nan=True):
                raise ValueError("mismatch "+key)
        if int(stats.n.sum())!=int(daily.ticks.sum()) or gaps!=daily.gaps.sum():
            raise ValueError("coverage")
        save(out,f"timings_{size}.csv",stats)
        save(out,f"scores_{size}.parquet",scores)
        summary.append(dict(size=size,batches=len(stats),ticks=stats.n.sum(),signals=len(scores),gaps=gaps,
            max_retained=stats.retained.max(),median_ms=stats.ms.median(),p95_ms=stats.ms.quantile(.95),
            compute_s=stats.ms.sum()/1000,median_span_s=stats.span.median()))
    save(out,"summary.csv",pd.DataFrame(summary))
    d.atomic(out/"complete.json",dict(seconds_last_invocation=time.monotonic()-start,peak_mb=ticks.peak_mb()))


if __name__=="__main__":
    main()

