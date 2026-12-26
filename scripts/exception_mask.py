"""D.38 retrospective masks. No terminal access, feature use or raw writes."""
from pathlib import Path
import json
from uuid import uuid4
from collections import Counter
if __package__:
    from . import clock_provenance as c
else:
    import clock_provenance as c
np,pl=c.np,c.pl
PRIOR=Path("reports/clock_v12d37_c18963a2f63d415a86b89e94218cbb4d/report.json")
MANIFEST=Path("reports/shock_v12d2_63ab30e69c114394880e37323ca6710d/frozen/manifest.json")
MODELS=["Ensemble_raw","LogTechnical_isotonic"]
OHLC=["open","high","low","close"]


def candles(ticks):
    return (ticks.with_columns((pl.col("time_msc")//60000*60).alias("time"))
            .group_by("time",maintain_order=True)
            .agg(pl.col("bid").first().alias("open"),pl.col("bid").max().alias("high"),
                 pl.col("bid").min().alias("low"),pl.col("bid").last().alias("close"),
                 pl.len().alias("observed_ticks")))


def compare(derived,bars):
    left=derived.select(["time"]+OHLC)
    right=bars.select(["time"]+OHLC)
    joined=left.join(right,on="time",how="full",coalesce=True)
    bad=pl.any_horizontal([(pl.col(k)-pl.col(k+"_right")).abs()>1e-8 for k in OHLC])
    return (joined.with_columns(pl.when(pl.col("open").is_null()).then(pl.lit("missing_ticks"))
            .when(pl.col("open_right").is_null()).then(pl.lit("missing_M1"))
            .when(bad).then(pl.lit("price")).otherwise(None).alias("reason"))
            .filter(pl.col("reason").is_not_null()).select("time","reason").sort("time").rows())


def verify_m5(minutes,bars):
    agg=(minutes.with_columns((pl.col("time")//300*300).alias("time"))
         .group_by("time",maintain_order=True).agg(pl.col("open").first(),pl.col("high").max(),
             pl.col("low").min(),pl.col("close").last(),pl.len().alias("n")))
    if not len(agg) or agg["n"].min()!=5 or compare(agg,bars):
        raise ValueError("M5 verification failed")
    return len(agg)


def overlaps(start,end,flags):
    # Closed prediction interval versus half-open exception intervals.
    if np.any(end<start):
        raise ValueError("reversed prediction interval")
    begins=np.sort([a for a,b,_ in flags])
    ends=np.sort([b for a,b,_ in flags])
    return begins.searchsorted(end,"right")>ends.searchsorted(start,"right")


def score(flags,source):
    stats={}
    hashes={}
    for month in range(3,10):
        path=source/f"2026-{month:02d}"/"predictions_60.parquet"
        hashes[str(path)]=c.digest(path)
        f=pl.read_parquet(path,columns=["available_ms","label_end_ms","label"]+MODELS)
        a,b,y=[f[k].to_numpy() for k in f.columns[:3]]
        known=np.isfinite(y)
        if not np.isin(y[known],[0.,1.]).all() or not (b-a==60000).all():
            raise ValueError("bad labels")
        masks={"all":np.ones(len(a),dtype=bool),
               "tick_review":~overlaps(a,b,[r for r in flags if r[2]!="missing_M1"]),
               "strict":~overlaps(a,b,flags)}
        for name,keep in masks.items():
            row=stats.setdefault(name,dict(n=0,positive=0,unknown=0,removed={},sse=dict.fromkeys(MODELS,0.)))
            row["unknown"]+=int((~known).sum())
            row["removed"][month]=int((~keep&known).sum())
            keep=keep&known
            row["n"]+=int(keep.sum())
            row["positive"]+=int(y[keep].sum())
            for model in MODELS:
                p=f[model].to_numpy()
                if not ((p>=0)&(p<=1)).all():
                    raise ValueError("bad forecast")
                row["sse"][model]+=float(np.square(p[keep]-y[keep]).sum())
    for row in stats.values():
        row["brier"]={k:v/row["n"] if row["n"] else None for k,v in row.pop("sse").items()}
    return stats,hashes


def run():
    prior=json.loads(PRIOR.read_text())
    out=Path("reports")/("mask_v12d38_"+uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    flags=[]
    checks={}
    if [r["day"] for r in prior["rows"]]!=list(map(str,c.DATES)):
        raise ValueError("unexpected date scope")
    for d,r in zip(c.DATES,prior["rows"]):
        if "metrics" not in r:
            if any(r[k]["state"]!="empty" for k in c.COLS):
                raise ValueError("unpaired partition")
            continue
        def read(kind,sha):
            path=c.BASE/kind/d.strftime("year=%Y/month=%m/day=%d.parquet")
            if c.digest(path)!=sha:
                raise ValueError("input changed")
            return pl.read_parquet(path,columns=c.COLS.get(kind,c.COLS["M1"]))
        ticks=read("ticks",r["ticks"]["sha"])
        bars=read("M1",r["M1"]["sha"])
        minutes=candles(ticks)
        issues=compare(minutes,bars)
        flags.extend((s*1000,s*1000+60000,reason) for s,reason in issues)
        times=ticks["time_msc"].to_numpy()
        flags.extend((int(times[i])+1,int(times[i+1]),"gap")
                     for i in np.flatnonzero(np.diff(times)>30000))
        if str(d)=="2026-08-28":
            if any(reason!="missing_M1" for _,reason in issues) or len(minutes)!=1380:
                raise ValueError("unexpected M1 reconstruction")
            checks=dict(m1_overlap=len(bars),derived=len(minutes),
                        m5=verify_m5(minutes,read("M5",r["m5_sha"])))
            minutes.write_parquet(out/"derived.tmp")
            (out/"derived.tmp").replace(out/"bid_m1_2026-08-28.parquet")
    counts=Counter(r[2] for r in flags)
    for reason,key in zip(("gap","missing_ticks","missing_M1","price"),
                          ("gaps_gt30s","bars_only","ticks_only","bid_ohlc_mismatch")):
        if counts[reason]!=prior["totals"][key]:
            raise ValueError(reason)
    flags.sort()
    stats,hashes=score(flags,Path(json.loads(MANIFEST.read_text())["source"]))
    pl.DataFrame(flags,schema=["start_ms","end_ms","reason"],orient="row").write_parquet(out/"mask.tmp")
    (out/"mask.tmp").replace(out/"exceptions.parquet")
    tmp=out/"report.tmp"
    tmp.write_text(json.dumps(dict(prior=str(PRIOR),sha=c.digest(PRIOR),checks=checks,
        counts=dict(counts),predictions=hashes,stats=stats,status="complete"),indent=2))
    tmp.replace(out/"report.json")
    print(checks,counts,stats)


if __name__=="__main__":
    run()
