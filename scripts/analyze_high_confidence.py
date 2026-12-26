import argparse,sys
from pathlib import Path

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")
    
ROOT=Path(__file__).resolve().parents[1]
def main():
    import polars as pl
    p=argparse.ArgumentParser(); p.add_argument('--report',type=Path); p.add_argument('--threshold',type=float,default=.70); a=p.parse_args()
    report=a.report or max((r for r in (ROOT/'reports').glob('ml_*') if (r/'predictions_09.parquet').exists()),key=lambda r:r.stat().st_mtime)
    files=[report/f'predictions_{m:02}.parquet' for m in range(3,10)]; q=pl.concat([pl.read_parquet(f) for f in files]); q=q.filter(pl.col('hgb_classifier')>a.threshold).sort('available_ms'); rows=[]
    for f in sorted((ROOT/'data/ml_v1').glob('????-??-??.parquet')):
        if not '2026-03-01'<=f.stem<'2026-10-01': continue
        v=pl.read_parquet(f); j=q.join(v,on=['available_ms','side'],how='inner',suffix='_feature');
        if j.height: rows.append(j)
    dest=report/'high_confidence'; dest.mkdir(exist_ok=True); q.write_csv(dest/'opportunities.csv')
    if rows:
        x=pl.concat(rows,how='diagonal_relaxed'); x.write_csv(dest/'enriched.csv'); print(x.select('side','target_pnl','hgb_classifier').describe())
    print('Raw opportunities:',q.height,'PnL:',q['target_pnl'].sum(),dest)
if __name__=='__main__': main()
