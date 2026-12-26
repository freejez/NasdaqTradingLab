import argparse,sys,json,os
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from research.regime_opportunity import enrich,analyze
import pandas as pd

def work(job):
    import polars as pl
    path,g=job
    if not path.exists(): raise FileNotFoundError(path)
    f=pl.read_parquet(path); cols=[c for c in f.columns if c.startswith(('velocity_','acceleration_','brownian_','rv_','efficiency_','imbalance_','tick_frequency_','shock_frequency_','recovery_','body_ratio_','ema_','atr_')) or c in ['available_ms','quote_ms','segment','spread','spread_ratio','volatility_ratio','volatility_regime','structure','direction']]
    return enrich(g,pd.DataFrame(f.select(cols).to_dict(as_series=False)))

def main():
    os.environ.setdefault('POLARS_MAX_THREADS','2')
    p=argparse.ArgumentParser(); p.add_argument('--regime-report',type=Path); p.add_argument('--validation-report',type=Path,action='append'); p.add_argument('--workers',type=int,default=2); args=p.parse_args()
    def latest(pattern):
        paths=sorted((ROOT/'reports').glob(pattern));
        if not paths: raise FileNotFoundError(pattern)
        return paths[-1]
    regime=args.regime_report or latest('regime_2025-12-01_2026-10-01_*'); reports=args.validation_report or [latest('validation_2025-12-01_2026-07-01_*'),latest('validation_2026-07-01_2026-10-01_*')]
    t=pd.concat([pd.read_csv(r/'trade_history.csv',dtype={'date':str}) for r in reports],ignore_index=True)
    if t.duplicated(['candidate','signal_ms']).any(): raise ValueError('Duplicate signals')
    if not t.date.between('2025-12-01','2026-09-30').all(): raise ValueError('Reserved period excluded')
    jobs=[(regime/'features'/f'{d}.parquet',g) for d,g in t.groupby('date')]
    with ProcessPoolExecutor(max_workers=args.workers) as pool: a=pd.concat(pool.map(work,jobs),ignore_index=True)
    cols=[c for c in a if c not in t.columns and c not in ['available_ms','quote_ms','segment','feature_age_ms']]
    coverage,quantiles,perf,monthly=analyze(a,cols)
    dest=ROOT/'reports'/f'regime_opportunities_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}'; dest.mkdir(parents=True)
    import polars as pl
    #pl.DataFrame(a.to_dict(orient='list'),nan_to_null=True).write_parquet(dest/'enriched_opportunities.parquet')
    # Convert Pandas missing values to Python None
    parquet_data = (
    a.astype(object)
    .where(a.notna(), None)
    .to_dict(orient="list")
    )

    # Export to Parquet
    pl.DataFrame(
    parquet_data,
    strict=True,
    infer_schema_length=None).write_parquet(
    dest / "enriched_opportunities.parquet")
    
    for name,df in [('feature_coverage',coverage),('feature_quantiles',quantiles),('univariate_performance',perf),('monthly_stability',monthly)]: df.to_csv(dest/f'{name}.csv',index=False)
    a.to_csv(dest/'enriched_opportunities.csv',index=False)
    perf[perf.feature.str.startswith('shock_frequency_')].to_csv(dest/'shock_frequency_analysis.csv',index=False)
    perf[perf.feature.str.startswith('brownian_')].to_csv(dest/'brownian_analysis.csv',index=False)
    perf[perf.feature.isin(['volatility_regime','structure','direction'])].to_csv(dest/'regime_performance.csv',index=False)
    (dest/'config.json').write_text(json.dumps({'regime':str(regime),'validation':[str(r) for r in reports],'workers':args.workers,'max_age_ms':2000,'exploratory':True},indent=2))
    import plotly.express as px
    chart=px.scatter(perf[perf.n>=20],x='n',y='expectancy',color='candidate',hover_data=['feature','bucket'],title='Exploratory buckets (n >= 20)'); chart.write_html(dest/'opportunity_report.html',include_plotlyjs=True)
    print(dest, 'matched',a.available_ms.notna().sum(),'of',len(a))
if __name__=='__main__': main()
