"""D.39 isolated upstream coverage audit."""
import os
for k in ("POLARS_MAX_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ.setdefault(k,"6")
import sys
import json
from pathlib import Path
from collections import Counter
from uuid import uuid4
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import clock_provenance as c
from src.ml.temporal import window_indices, targets
from src.research.adaptive import bar_features
from build_predictive_dataset import build,H
import pandas as pd

pl,np=c.pl,c.np
DAY="2026-08-28"
MASK=Path("reports/mask_v12d38_cc985308ae594706a6df8958b1780f52")
T="available_ms"


def atr_at(bars,signals,continuous):
    time=bars["time"].to_numpy()
    if np.any(np.diff(time)<=0):
        raise ValueError("unsorted minutes")
    features=bar_features(pd.DataFrame(bars.to_dict(as_series=False)),60)
    ends=features[T].to_numpy()
    idx=ends.searchsorted(signals,"right")-1
    ok=(idx>=0)&(signals-ends[idx]<=120000)
    if continuous:
        ok &= (idx>=14)&(time[idx]-time[np.maximum(idx-14,0)]==840)
    return np.where(ok,features.atr_60.to_numpy()[idx],np.nan)


def gate(keys,atr,times,seg,ticks):
    counts=Counter()
    keep=[]
    for (s,side),v in zip(keys,atr,strict=True):
        i=times.searchsorted(s)
        if i>=len(times) or times[i]!=s:
            counts["no_regime"]+=1
        elif not np.isfinite(v) or v<=0:
            counts["atr"]+=1
        elif window_indices(times,seg,s,1,60) is None:
            counts["past"]+=1
        elif targets(*ticks,s,side,v) is None:
            counts["future"]+=1
        else:
            keep.append((s,side))
    return dict(rejected=dict(counts),rows=len(keep),signals=len({s for s,_ in keep})),keep


def run():
    base=Path("reports/predictive_dataset_v124")
    temporal=Path(json.loads((base/"config.json").read_text())["source"])
    cfg=json.loads((temporal/"config.json").read_text())
    ml=Path(cfg["ml_dataset"])
    adaptive=Path(json.loads((ml/"manifest.json").read_text())["source"])
    source=Path(json.loads(Path("reports/shock_v12d2_63ab30e69c114394880e37323ca6710d/frozen/manifest.json").read_text())["source"])
    hashes={}
    def read(path,cols):
        hashes[str(path)]=c.digest(path)
        return pl.read_parquet(path,columns=cols)
    name=DAY+".parquet"
    cols=[T,"side"]
    raw=read(adaptive/"dataset"/name,cols)
    data=read(ml/name,cols+["atr_60"])
    keys=data.select(cols).rows()
    if len(set(keys))!=len(keys) or set(raw.rows())!=set(keys):
        raise ValueError("ML lineage")
    g=read(Path(cfg["regime"])/"features"/name,[T,"segment","quote_ms"]).sort(T)
    if (g["quote_ms"]>=g[T]).any():
        raise ValueError("regime clock")
    tick=read(c.BASE/"ticks/year=2026/month=08/day=28.parquet",c.COLS["ticks"])
    ticks=tuple(tick[k].to_numpy() for k in ("time_msc","bid","ask"))
    bars=["time","high","low","close"]
    prev=read(c.BASE/"M1/year=2026/month=08/day=27.parquet",bars).tail(15)
    original=read(c.BASE/"M1/year=2026/month=08/day=28.parquet",bars)
    rebuilt=read(MASK/"bid_m1_2026-08-28.parquet",bars)
    saved=read(temporal/DAY/"targets.parquet",cols).rows()
    market=read(base/"market"/name,[T])[T].to_list()
    pred=read(source/"2026-08/predictions_60.parquet",[T])[T].to_numpy()
    start=1787875200000
    pred=pred[(pred>=start)&(pred<start+86400000)]
    if not sorted(set(s for s,_ in saved))==sorted(market)==sorted(pred.tolist()):
        raise ValueError("downstream grid mismatch")
    stats=dict(adaptive=len(raw),ml=len(keys),ml_signals=data[T].n_unique(),archived=len(pred))
    signals=data[T].to_numpy()
    out=Path("reports")/("coverage_v12d39_"+uuid4().hex)
    out.mkdir()
    window=build(*ticks,int(signals[0]))[0]
    for label,minutes,continuous in [("original",original,False),("restored",rebuilt,False),("continuous",rebuilt,True)]:
        atr=atr_at(pl.concat([prev,minutes]),signals,continuous)
        if label=="original" and not np.allclose(atr,data["atr_60"].to_numpy(),equal_nan=True):
            raise ValueError("ATR reproduction")
        audit,keep=gate(keys,atr,g[T].to_numpy(),g["segment"].to_numpy(),ticks)
        if label=="original" and sorted(keep)!=sorted(saved):
            raise ValueError("temporal reproduction")
        grid=sorted(set(s for s,_ in keep))
        audit.update(added=len(set(grid)-set(market)),lost=len(set(market)-set(grid)))
        flags={f"past_{h}s":[window(s-h*1000,h,"balanced") is not None for s in grid] for h in H}
        audit["past_valid"]={k:sum(v) for k,v in flags.items()}
        audit["all_valid"]=sum(all(v) for v in zip(*flags.values()))
        stats[label]=audit
        frame=pl.DataFrame({T:grid,"archived":np.isin(grid,market),**flags})
        frame.write_parquet(out/"grid.tmp")
        (out/"grid.tmp").replace(out/(label+".parquet"))
    tmp=out/"report.tmp"
    tmp.write_text(json.dumps(dict(status="complete",sources=hashes,stats=stats),indent=2))
    tmp.replace(out/"report.json")
    print(out,stats)


if __name__=="__main__":
    run()
