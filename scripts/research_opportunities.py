import argparse,sys,json,time
from pathlib import Path
from datetime import date,datetime,timezone
import polars as pl
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from research.conditional import study,rows,GRID,H,B

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=ROOT/'data/raw/live/VantageMarkets-Live_4/NAS100.r');p.add_argument('--start',type=date.fromisoformat,required=True);p.add_argument('--end',type=date.fromisoformat,required=True)
    for name,default in [('gap-seconds',30),('cooldown-seconds',60),('latency-ms',100)]:p.add_argument('--'+name,type=int,default=default)
    for name in ['slippage-points','commission-points']:p.add_argument('--'+name,type=float,default=0.)
    p.add_argument('--min-events',type=int,default=100);a=p.parse_args()
    if a.start>=a.end or min(a.gap_seconds,a.cooldown_seconds,a.min_events)<=0 or min(a.latency_ms,a.slippage_points,a.commission_points)<0:p.error('Invalid parameters')
    files=[]
    for f in sorted((a.source/'ticks').glob('year=*/month=*/day=*.parquet')):
        d=date(int(f.parent.parent.name[5:]),int(f.parent.name[6:]),int(f.stem[4:]))
        if a.start<=d<a.end:files.append((d,f))
    if not files:p.error('No matching partitions')
    run=ROOT/'reports'/f'conditional_{a.start}_{a.end}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}';run.mkdir(parents=True)
    (run/'config.json').write_text(json.dumps({**vars(a),'grid':GRID,'horizons':H.tolist(),'barriers':B.tolist()},default=str,indent=2))
    total={};daily=[]
    for k,(d,f) in enumerate(files,1):
        start=time.monotonic();df=pl.read_parquet(f,columns=['time_msc','bid','ask']);t,b,q=(df[c].to_numpy() for c in ['time_msc','bid','ask']);lo=int(datetime.combine(d,datetime.min.time(),timezone.utc).timestamp()*1000)
        if not len(t) or np.any((t<lo)|(t>=lo+86400000)):raise ValueError(f'Invalid partition {f}')
        r=study(t,b,q,a.gap_seconds*1000,a.cooldown_seconds*1000,a.latency_ms,a.slippage_points,a.commission_points)
        for key,v in r.items():
            if key not in total:total[key]=np.zeros_like(v)
            total[key]+=v
        rr=list(rows(r))
        if rr:pl.DataFrame(rr,schema_overrides={'profit_factor':pl.Float64}).with_columns(pl.lit(str(d)).alias('date')).write_parquet(run/f'daily_{d}.parquet')
        print(f'{k}/{len(files)} {d}: {len(rr)} configurations, {time.monotonic()-start:.1f}s',flush=True)
    rr=list(rows(total))
    if not rr:raise RuntimeError('No eligible events')
    df=pl.DataFrame(rr,schema_overrides={'profit_factor':pl.Float64});df.write_parquet(run/'configurations.parquet');df.write_csv(run/'configurations.csv')
    df.filter(pl.col('n')>=a.min_events).sort('expectancy',descending=True).head(100).write_csv(run/'top100.csv');print(run)
if __name__=='__main__':main()
