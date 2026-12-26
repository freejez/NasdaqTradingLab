"""D.17 local event replay. No broker or order interface."""
import sys,sqlite3,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liquidity_drift as drift
import liquidity_stress as stress
from liquidity_stress import d,v,T,pl,np,pd,time,uuid,save,H,W,outage,logit,expit,json,offset

SOURCE=d.R/"stress_v12d15_216327b9a8e744878c0142dedd9e77fa"
PLAN=Path("docs/plans/V1.2D.17_SHADOW.md")
START=d.stamp("2026-03-01")
STOP=d.stamp("2026-10-01")
BATCH=10000


class Shadow:
    def __init__(self,state=None):
        self.last=START-1
        self.signal=START-1
        self.cut=-1
        self.month=0
        self.shift=0.
        self.n=0
        self.history={}
        if state:
            self.__dict__.update(json.loads(state))
            self.history={int(k):val for k,val in self.history.items()}

    def predict(self,t,p,ready=True):
        if not START<=t<STOP or t<self.last or t<=self.signal or not 0<p<1:
            raise ValueError("invalid signal")
        self.last=self.signal=t
        cut=t//H*H
        if cut!=self.cut:
            month=time.gmtime(t//1000).tm_mon
            if month!=self.month:
                self.history.clear()
                self.month=month
            self.history={k:r for k,r in self.history.items() if k>=cut-W}
            rows=[r for r in self.history.values() if 0<r[1]<cut and r[2] is not None]
            self.n=len(rows)
            self.shift=0.
            if self.n>=100:
                probs,_,y=np.asarray(rows).T
                self.shift=float(offset(logit(probs),y))
            self.cut=cut
        if not ready:
            return None
        self.history[t]=[p,0,None]
        return float(expit(logit(p)+self.shift)) if self.shift else p

    def observe(self,t,end,receipt,y):
        if not t<end<=receipt<STOP or receipt<self.last or y not in (0,1,None):
            raise ValueError("invalid outcome")
        if t not in self.history or self.history[t][1]:
            raise ValueError("unknown, expired or duplicate outcome")
        self.history[t][1:]=[receipt,y]
        self.last=receipt


def events(f,gap):
    t=f[T].to_numpy()
    end=f.end60.to_numpy()
    valid=f.widen1.notna().to_numpy()
    if np.any(np.diff(t)<=0) or not np.array_equal(valid,end>t):
        raise ValueError("archive timeline")
    lost,discard,_=outage(t,end)
    items=[]
    for i,(signal,p) in enumerate(zip(t.tolist(),f.Clock.tolist())):
        ready=not (gap and lost[i])
        items.append((signal,1,signal,p,ready))
        if ready and valid[i]:
            y=None if gap and discard[i] else float(f.widen1.iat[i])
            items.append((int(end[i]),0,signal,y,True))
    return sorted(items)


def chunk(path,key,items,size):
    db=sqlite3.connect(path)
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS checkpoint(id INTEGER PRIMARY KEY, config TEXT, cursor INTEGER, state TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS journal(seq INTEGER PRIMARY KEY, stamp INTEGER, signal INTEGER, kind TEXT, value REAL, forecast REAL, cutoff INTEGER, n INTEGER, shift REAL)")
            record=db.execute("SELECT config,cursor,state FROM checkpoint WHERE id=1").fetchone()
            if record and record[0]!=key:
                raise ValueError("incompatible checkpoint")
            pos=record[1] if record else 0
            if pos!=db.execute("SELECT coalesce(max(seq),0) FROM journal").fetchone()[0] or pos>len(items):
                raise ValueError("journal position")
            engine=Shadow(record[2] if record else None)
            rows=[]
            for stamp,signal,t,value,ready in items[pos:pos+size]:
                if signal:
                    score=engine.predict(t,value,ready)
                    kind="signal" if ready else "gap"
                else:
                    engine.observe(t,stamp,stamp,value)
                    score=None
                    kind="invalidated" if value is None else "outcome"
                rows.append((pos+1,stamp,t,kind,value,score,engine.cut,engine.n,engine.shift))
                pos+=1
            db.executemany("INSERT INTO journal VALUES(?,?,?,?,?,?,?,?,?)",rows)
            db.execute("INSERT OR REPLACE INTO checkpoint VALUES(1,?,?,?)",
                       (key,pos,json.dumps(vars(engine),allow_nan=False)))
            return pos
    finally:
        db.close()


def run(f,out,mode,key):
    path=out/(mode+".sqlite")
    items=events(f,mode=="Feed")
    pos=0
    while pos<len(items):
        pos=chunk(path,key+mode,items,BATCH)
        print(mode,pos,flush=True)
    db=sqlite3.connect(path)
    try:
        q=pd.read_sql_query("SELECT signal,forecast,n,shift FROM journal WHERE kind IN ('signal','gap') ORDER BY seq",db)
    finally:
        db.close()
    if not np.array_equal(q.signal,f[T]) or not np.array_equal(q.forecast,f[mode],equal_nan=True):
        raise ValueError("archive mismatch "+mode)
    q["day"]=f.day
    q["truth"]=f.widen1
    q["cold"]=q.n<100
    q["high"]=q.forecast>=.8
    q["error"]=q.forecast-q.truth
    q["loss"]=q.error**2
    q["mode"]=mode
    return q


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    start=time.monotonic()
    path=SOURCE/"predictions.parquet"
    sha=v.sha(path)
    if sha!=json.loads((SOURCE/"complete.json").read_text())["sha"]:
        raise ValueError("archive")
    config=dict(source=str(path),sha=sha,plan=v.sha(PLAN),features=["Clock"],threads=6,
        scripts=[v.sha(Path(x)) for x in (__file__,drift.__file__,stress.__file__)],
        batch=BATCH,months=list(range(3,10)),window_hours=120,minimum=100)
    out=args.resume or d.R/("shadow_v12d17_"+uuid.uuid4().hex)
    if args.resume:
        if (out/"complete.json").exists() or json.loads((out/"config.json").read_text())!=config:
            raise ValueError("completed or incompatible run")
    else:
        out.mkdir()
        d.atomic(out/"config.json",config)
    print(out,flush=True)
    f=pd.DataFrame(pl.read_parquet(path,columns=[T,"Clock","day","end60","widen1","Nominal","Feed"]).to_dict(as_series=False))
    result=pd.concat([run(f,out,m,json.dumps(config,sort_keys=True)) for m in ["Nominal","Feed"]],ignore_index=True)
    daily=result.groupby(["mode","day"]).agg(candidates=("signal","size"),emitted=("forecast","count"),
        scored=("loss","count"),brier=("loss","mean"),bias=("error","mean"),high=("high","sum"),cold=("cold","sum")).reset_index()
    save(out,"daily.csv",daily)
    save(out,"predictions.parquet",result)
    high=result[result.high & result.truth.notna()].groupby(["mode","day"]).agg(
        n=("truth","size"),forecast=("forecast","mean"),rate=("truth","mean")).reset_index()
    save(out,"high.csv",high)
    d.atomic(out/"complete.json",dict(seconds_this_invocation=time.monotonic()-start,matched=len(result),
        sha=v.sha(out/"predictions.parquet")))


if __name__=="__main__":
    main()
