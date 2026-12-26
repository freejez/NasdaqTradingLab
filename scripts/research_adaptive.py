import argparse, os, sys, json
from pathlib import Path
from datetime import date,datetime,timezone
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
os.environ.setdefault('POLARS_MAX_THREADS','2')

def work(job):
    import numpy as np
    import pandas as pd
    import polars as pl
    from src.research.adaptive import enrich,events,label,segments
    path,source,dest,barpaths,args=job
    d=date.fromisoformat(path.stem)
    raw=source/'ticks'/f'year={d.year:04}'/f'month={d.month:02}'/f'day={d.day:02}.parquet'
    q=pl.read_parquet(raw,columns=['time_msc','bid','ask']).sort('time_msc',maintain_order=True)
    t,b,a=[q[c].to_numpy() for c in ('time_msc','bid','ask')]
    f=pd.DataFrame(pl.read_parquet(path).to_dict(as_series=False))
    bars={s:pd.DataFrame(pl.read_parquet(p).to_dict(as_series=False)) for s,p in barpaths.items()}
    f=enrich(f,bars); seg=segments(t,b,a); ends=np.array([t[y-1] for x,y in seg]); rows=[]
    cache={}
    for i,family,w,level,direction in events(f,args.cooldown):
        r=f.iloc[i]; signal=int(r.available_ms); k=np.searchsorted(ends,signal)
        if k>=len(seg): continue
        x,y=seg[k]
        if signal<t[x] or signal-int(r.quote_ms)>2000 or int(r.quote_ms)<t[x]: continue
        for mode,side in [('reversal',-direction),('continuation',direction)]:
            key=(signal,side)
            if key not in cache: cache[key]=label(t[x:y],b[x:y],a[x:y],signal,side,args.latency_ms,args.slippage_points,args.commission_points,args.tp,args.sl)
            result=cache[key]
            if result is not None: rows.append(dict(r.to_dict(),date=str(d),family=family,window=w,threshold=level,impulse_direction=direction,mode=mode,side=side,**result))
    if not rows: return []
    df=pd.DataFrame(rows); p=dest/f'{d}.parquet'; pl.DataFrame(df.astype(object).where(df.notna(),None).to_dict('list'),infer_schema_length=None).write_parquet(p,compression='zstd')
    return df.groupby(['family','window','threshold','impulse_direction','mode','side']).target_pnl.agg(n='size',pnl='sum',gross_profit=lambda x:x.clip(lower=0).sum(),gross_loss=lambda x:-x.clip(upper=0).sum()).reset_index().assign(date=str(d)).to_dict('records')

def main():
    import pandas as pd
    import polars as pl
    from src.research.adaptive import bar_features
    p=argparse.ArgumentParser(); p.add_argument('--start',type=date.fromisoformat,default=date(2025,12,1)); p.add_argument('--end',type=date.fromisoformat,default=date(2026,10,1)); p.add_argument('--workers',type=int,default=2); p.add_argument('--regime',type=Path); p.add_argument('--source',type=Path,default=ROOT/'data/raw/live/VantageMarkets-Live_4/NAS100.r'); p.add_argument('--cooldown',type=int,default=60); p.add_argument('--latency-ms',type=int,default=200); p.add_argument('--slippage-points',type=float,default=.25); p.add_argument('--commission-points',type=float,default=.5); p.add_argument('--tp',type=float,default=50); p.add_argument('--sl',type=float,default=50); args=p.parse_args()
    if not date(2025,12,1)<=args.start<args.end<=date(2026,10,1) or args.workers<1 or min(args.tp,args.sl,args.cooldown)<=0 or min(args.latency_ms,args.slippage_points,args.commission_points)<0: p.error('Invalid parameters or reserved period')
    regime=args.regime or max((ROOT/'reports').glob('regime_2025-12-01_2026-10-01_*'),key=lambda x:x.stat().st_mtime)
    paths=[x for x in sorted((regime/'features').glob('*.parquet')) if args.start<=date.fromisoformat(x.stem)<args.end]
    if not paths: raise RuntimeError('No feature partitions')
    dest=ROOT/'reports'/f'adaptive_{args.start}_{args.end}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}'; (dest/'dataset').mkdir(parents=True)
    (dest/'config.json').write_text(json.dumps({**vars(args),'regime':regime,'horizon':600},default=str,indent=2))
    barpaths={}
    for frame,s in [('M1',60),('M5',300),('M15',900)]:
        files=[x for x in sorted((args.source/frame).glob('year=*/month=*/day=*.parquet')) if date.fromisoformat(f'{x.parent.parent.name[5:]}-{x.parent.name[6:]}-{x.stem[4:]}')<args.end]
        if not files: raise RuntimeError(f'Missing {frame}')
        b=pd.DataFrame(pl.read_parquet(files,columns=['time','close','high','low']).to_dict(as_series=False)); v=bar_features(b,s); bp=dest/f'bars_{frame}.parquet'; pl.DataFrame(v.astype(object).where(v.notna(),None).to_dict('list'),infer_schema_length=None).write_parquet(bp); barpaths[s]=bp
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for path,r in zip(paths,pool.map(work,[(x,args.source,dest/'dataset',barpaths,args) for x in paths])):
            rows.extend(r); print(path.stem,len(r),flush=True)
    if not rows: raise RuntimeError('No opportunities')
    daily=pd.DataFrame(rows); daily.to_csv(dest/'daily_performance.csv',index=False)
    keys=['family','window','threshold','impulse_direction','mode','side']; summary=daily.groupby(keys)[['n','pnl','gross_profit','gross_loss']].sum().reset_index(); summary['expectancy']=summary.pnl/summary.n; summary['profit_factor']=summary.gross_profit/summary.gross_loss.replace(0,float('nan')); summary.to_csv(dest/'summary.csv',index=False)
    daily['month']=daily.date.str[:7]; daily.groupby(keys+['month'])[['n','pnl','gross_profit','gross_loss']].sum().reset_index().to_csv(dest/'monthly_performance.csv',index=False)
    print(dest)
if __name__=='__main__': main()
