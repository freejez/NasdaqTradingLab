import argparse,json,sys,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np
from src.ml.temporal import *

def main():
    import polars as pl
    p=argparse.ArgumentParser(); p.add_argument('--start',default='2025-12-01'); p.add_argument('--end',default='2026-10-01'); p.add_argument('--regime',type=Path); p.add_argument('--ml-dataset',type=Path,default=ROOT/'data/ml_v1'); p.add_argument('--source',type=Path,default=ROOT/'data/raw/live/VantageMarkets-Live_4/NAS100.r'); p.add_argument('--limit-per-day',type=int,default=0); a=p.parse_args()
    if not '2025-12-01'<=a.start<a.end<='2026-10-01' or a.limit_per_day<0: p.error('Invalid or reserved dates')
    regime=a.regime or max((ROOT/'reports').glob('regime_2025-12-01_2026-10-01_*'),key=lambda x:x.stat().st_mtime)
    dest=ROOT/'reports'/('temporal_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')); dest.mkdir(parents=True)
    config={**vars(a),'regime':regime,'channels':CHANNELS,'scales':SCALES,'barriers':BARRIERS,'latency_ms':200,'slippage_per_fill':.25,'commission_roundtrip':.5,'barrier_floor':3,'seed':42}; (dest/'config.json').write_text(json.dumps(config,default=str,indent=2)); audit=[]
    for f in sorted(a.ml_dataset.glob('????-??-??.parquet')):
        day=f.stem
        if not a.start<=day<a.end: continue
        start=time.perf_counter(); y,m,d=day.split('-'); folder=dest/day; folder.mkdir()
        g=pl.read_parquet(regime/'features'/f.name,columns=['available_ms','segment','quote_ms']+CHANNELS).sort('available_ms'); times=g['available_ms'].to_numpy(); seg=g['segment'].to_numpy(); x=g.select(CHANNELS).cast(pl.Float32).to_numpy().copy(); x[~np.isfinite(x)]=np.nan
        if np.any(np.diff(times)<=0) or np.any(g['quote_ms'].to_numpy()>=times): raise ValueError('Noncausal feature timestamps')
        for name,value in [('times',times),('segments',seg),('channels',x)]: np.save(folder/(name+'.npy'),value)
        q=pl.read_parquet(a.source/'ticks'/f'year={y}'/f'month={m}'/f'day={d}.parquet',columns=['time_msc','bid','ask']).sort('time_msc',maintain_order=True); t,b,ask=[q[c].to_numpy() for c in ('time_msc','bid','ask')]
        v=pl.read_parquet(f,columns=['available_ms','side','atr_60']); total=v.height
        if a.limit_per_day and total>a.limit_per_day: v=v.sample(n=a.limit_per_day,seed=42)
        rows=[]; missing=0; invalid=0
        for r in v.iter_rows(named=True):
            signal=r['available_ms']; atr=r['atr_60']; idx=np.searchsorted(times,signal)
            if idx>=len(times) or times[idx]!=signal or atr is None or not np.isfinite(atr) or atr<=0: invalid+=1; continue
            coverage=[window_indices(times,seg,signal,*s) is not None for s in SCALES]
            if not coverage[0]: missing+=1; continue
            label=targets(t,b,ask,signal,r['side'],atr)
            if label is None: invalid+=1; continue
            rows.append({**r,**{f'window_{s[0]}s':ok for s,ok in zip(SCALES,coverage)},**label})
        if rows: pl.DataFrame(rows).write_parquet(folder/'targets.parquet',compression='zstd')
        audit.append({'date':day,'input':total,'sampled':v.height,'saved':len(rows),'missing_short_window':missing,'invalid_or_incomplete_target':invalid,'seconds':time.perf_counter()-start,'channel_bytes':x.nbytes,'missing_channel_values':int(np.isnan(x).sum()),**{f'coverage_{s[0]}s':sum(r[f'window_{s[0]}s'] for r in rows) for s in SCALES}}); pl.DataFrame(audit).write_csv(dest/'audit.csv'); print(audit[-1],flush=True)
    if not audit: raise RuntimeError('No matching partitions')
    print(dest)
if __name__=='__main__': main()
