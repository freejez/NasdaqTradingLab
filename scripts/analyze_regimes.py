import argparse, sys, json
from pathlib import Path
from datetime import date, timedelta
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))

def work(job):
    import polars as pl
    from src.research.regime.engine import features
    src,d,dest,gap=job
    f=src/f'year={d.year:04d}'/f'month={d.month:02d}'/f'day={d.day:02d}.parquet'
    if not f.exists(): return None
    a=features(pl.read_parquet(f),gap)
    if a.is_empty(): return None
    p=dest/f'{d}.parquet'; tmp=p.with_suffix('.tmp'); a.write_parquet(tmp,compression='zstd'); tmp.replace(p)
    return a.group_by('volatility_regime','structure','direction').agg(pl.len().alias('seconds'),pl.col('shock_start').sum().alias('shocks'),pl.col('spread').mean().alias('spread_mean')).with_columns(pl.lit(str(d)).alias('date'))

def main():
    import os
    os.environ.setdefault('POLARS_MAX_THREADS','2')
    import polars as pl
    import plotly.express as px
    from datetime import datetime, timezone
    p=argparse.ArgumentParser(); p.add_argument('--start',required=True,type=date.fromisoformat); p.add_argument('--end',required=True,type=date.fromisoformat); p.add_argument('--workers',type=int,default=2); p.add_argument('--gap-seconds',type=int,default=30); p.add_argument('--source',type=Path,default=ROOT/'data/raw/live/VantageMarkets-Live_4/NAS100.r/ticks'); args=p.parse_args()
    if args.end<=args.start or args.workers<1 or args.gap_seconds<1: p.error('invalid range or workers')
    dest=ROOT/'reports'/f'regime_{args.start}_{args.end}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}'; (dest/'features').mkdir(parents=True)
    (dest/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    jobs=[(args.source,args.start+timedelta(days=i),dest/'features',args.gap_seconds) for i in range((args.end-args.start).days)]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job,result in zip(jobs,pool.map(work,jobs)):
            print(job[1], 'missing/empty' if result is None else 'saved',flush=True)
            if result is not None: rows.append(result)
    if not rows: raise RuntimeError('No data processed')
    a=pl.concat(rows); a.write_csv(dest/'daily_regimes.csv'); a.write_parquet(dest/'daily_regimes.parquet')
    b=a.group_by('date','volatility_regime').agg(pl.col('seconds').sum(),pl.col('shocks').sum()).sort('date'); b.write_csv(dest/'daily_volatility.csv')
    fig=px.bar(b.to_dicts(),x='date',y='seconds',color='volatility_regime',title='Observed seconds by volatility regime'); fig.write_html(dest/'regime_report.html',include_plotlyjs=True)
    print(dest)
if __name__=='__main__': main()
