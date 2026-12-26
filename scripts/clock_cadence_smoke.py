"""D.20 one-second tick-to-SQLite timing with nominal historical feedback."""
from liquidity_clock import Clock,START,st,li,diag,pl,np,pd,d,uuid,save,time,T,SOURCE


def main():
    out=d.R/("clock_smoke_v12d20_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    begin=START+14*3600000
    stop=begin+600000
    ticks=pl.scan_parquet(diag.build.path_for("2026-09-01")).select(st.COLS).filter(
        pl.col("time_msc")<stop).collect()
    ref=pl.read_parquet(SOURCE/"scores_4096.parquet").filter(pl.col("signal")<=stop)
    feedback=sorted((e if e>0 else t+62000,t,int(y) if e>0 else None)
                    for t,_,_,e,y in ref.rows())
    expected={s:p for s,_,p,_,_ in ref.rows()}
    clock=Clock(out/"smoke.sqlite","smoke")
    model=li.load()
    engine=st.Stream(model)
    ts=ticks["time_msc"].to_numpy()
    pos=int(ts.searchsorted(begin))
    warm=ticks.head(pos)
    # Prime candidate cooldowns and calibration from the completed prefix only.
    x=engine.candidates(warm,begin)
    raw=dict(zip(x[T].to_list(),li.study.score(model,st.ticks.prepare(x)).tolist()))
    ends=np.r_[np.flatnonzero(np.diff(ts[:pos]//1000)),pos-1]
    quotes=dict(zip(((ts[ends]//1000+1)*1000).tolist(),ts[ends].tolist()))
    engine.cut=begin
    engine.tail=warm.filter(pl.col("time_msc")>=begin-st.SPAN)
    i=0
    def deliver(cut):
        nonlocal i
        while i<len(feedback) and feedback[i][0]<=cut:
            end,s,y=feedback[i]
            clock.observe(s,end,end,y)
            i+=1
    for t in range(START+1000,begin+1,1000):
        deliver(t)
        clock.beat(t,quotes.get(t),raw.get(t))
    rows=[]
    actual={}
    for t in range(begin+1000,stop+1,1000):
        tic=time.perf_counter()
        deliver(t)
        j=int(ts.searchsorted(t))
        quote=None
        score=None
        if j>pos:
            chunk=ticks.slice(pos,j-pos)
            st.ticks.validate(chunk,START)
            quote=int(ts[j-1])
            block=pl.concat([engine.tail,chunk])
            x=engine.candidates(block,t)
            if x is not None:
                if x[T].to_list()!=[t]:
                    raise ValueError("unexpected stamp")
                score=li.risk(model,x)
            engine.tail=block.filter(pl.col("time_msc")>=t-st.SPAN)
        engine.cut=t
        p=clock.beat(t,quote,score)
        elapsed=1000*(time.perf_counter()-tic)
        if p is not None:
            actual[t]=p
        rows.append(dict(t=t,ticks=j-pos,published=p is not None,ms=elapsed))
        pos=j
    expected={s:p for s,p in expected.items() if begin<s<=stop}
    if not actual or actual!=expected:
        raise ValueError("smoke mismatch")
    frame=pd.DataFrame(rows)
    save(out,"timings.csv",frame)
    pub=frame[frame.published].ms
    result=dict(beats=len(rows),empty=clock.empty-sum(t not in quotes for t in range(START+1000,begin+1,1000)),
        signals=len(pub),pending=len(clock.pending),median_ms=pub.median(),p95_ms=pub.quantile(.95),
        max_ms=pub.max(),all_p95_ms=frame.ms.quantile(.95))
    clock.commit()
    clock.db.close()
    d.atomic(out/"complete.json",result)
    print(result)


if __name__=="__main__":
    main()
