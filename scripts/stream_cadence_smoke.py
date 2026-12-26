"""D.19 real tick smoke at one-second input cadence, September 1 UTC."""
from liquidity_stream import Stream,li,diag,pl,np,time,START,d,uuid,REF,save,pd


def main():
    out=d.R/("cadence_v12d19_"+uuid.uuid4().hex)
    out.mkdir()
    engine=Stream(li.load())
    begin=START+14*3600000
    stop=begin+600000
    ticks=pl.scan_parquet(diag.build.path_for("2026-09-01")).select("time_msc","bid","ask").filter(
        pl.col("time_msc")<stop).collect()
    t=ticks["time_msc"].to_numpy()
    pos=t.searchsorted(begin)
    for chunk in ticks.head(pos).iter_slices(4096):
        engine.consume(chunk,START)
    rows=[]
    output=[]
    for end in range(begin+1000,stop+1,1000):
        j=t.searchsorted(end)
        if j==pos:
            continue
        chunk=ticks.slice(int(pos),int(j-pos))
        tic=time.perf_counter()
        output.extend(engine.consume(chunk,START))
        rows.append(dict(end=end,n=int(j-pos),ms=1000*(time.perf_counter()-tic)))
        pos=j
    expected=pl.read_parquet(REF/"predictions.parquet").filter(
        pl.col("signal").is_between(begin,int(t[-1])-62000)).select("signal","forecast").rows()
    actual=[(s,p) for s,_,p,_,_ in output if begin<=s<=t[-1]-62000]
    if not expected or actual!=expected:
        raise ValueError("cadence parity")
    frame=pd.DataFrame(rows)
    save(out,"timings.csv",frame)
    result=dict(nonempty=len(rows),signals=len(actual),median=frame.ms.median(),p95=frame.ms.quantile(.95),maximum=frame.ms.max())
    d.atomic(out/"complete.json",result)
    print(out,result)


if __name__=="__main__":
    main()
