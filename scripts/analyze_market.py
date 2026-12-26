import argparse
from pathlib import Path
from datetime import date, datetime, timezone
import sys
import numpy as np
import polars as pl
import plotly.express as px
from plotly.offline import get_plotlyjs
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from research.engine import quality, features, dynamics


def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,default=ROOT/'data/raw/live/VantageMarkets-Live_4/NAS100.r'); p.add_argument('--start',type=date.fromisoformat,required=True); p.add_argument('--end',type=date.fromisoformat,required=True); p.add_argument('--gap-seconds',type=int,default=30); p.add_argument('--frames',default='1,5,10,30,60,300'); a=p.parse_args()
    frames=sorted(set(map(int,a.frames.split(','))))
    if a.start>=a.end or a.gap_seconds<=0 or min(frames)<=0: p.error('Invalid dates, gap or frames')
    files=sorted((a.source/'ticks').glob('year=*/month=*/day=*.parquet'))
    if not files: p.error(f'No tick files in {a.source}')
    run=ROOT/'reports'/f'research_{a.start}_{a.end}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}'; run.mkdir(parents=True)
    daily=[]; gaps=[]; velocities=[]; sessions=[]; coverage=[]
    for path in files:
        day=date(int(path.parent.parent.name[5:]),int(path.parent.name[6:]),int(path.stem[4:]))
        if not a.start<=day<a.end: continue
        label=day.isoformat(); print(label,flush=True)
        try:
            df=pl.read_parquet(path,columns=['time_msc','bid','ask']); t,bid,ask=(df[c].to_numpy() for c in ['time_msc','bid','ask'])
            q,valid=quality(t,bid,ask,a.gap_seconds*1000)
            lo=int(datetime.combine(day,datetime.min.time(),timezone.utc).timestamp()*1000); inside=(t>=lo)&(t<lo+86400000); q['outside_day']=int((~inside).sum()); daily.append({'date':label,**q})
            if q['reversals'] or q['outside_day'] or not len(t): raise ValueError('Unordered, empty or out-of-day partition')
            t,bid,ask=t[valid],bid[valid],ask[valid]
            if not len(t): raise ValueError('No valid quotes')
            mid=(bid+ask)/2; spread=ask-bid; delta=np.diff(t); cut=np.flatnonzero(delta>a.gap_seconds*1000)
            daily[-1].update(spread_mean=float(spread.mean()),spread_p95=float(np.percentile(spread,95)),spread_median=float(np.median(spread)),range_points=float(np.ptp(mid)),first_ms=int(t[0]),last_ms=int(t[-1]),variation_points=float(np.sqrt(np.sum(np.diff(mid)[delta<=a.gap_seconds*1000]**2))))
            for i in cut: gaps.append(dict(date=label,start_ms=int(t[i]),end_ms=int(t[i+1]),gap_seconds=float(delta[i]/1000)))
            for h,v in dynamics(t,mid,gap_ms=a.gap_seconds*1000).items(): velocities.append(dict(date=label,horizon_seconds=h,**v))
            # UTC hourly bins; no assumptions about exchange session hours.
            hour=(t//3600000)%24
            for h in np.unique(hour):
                mask=hour==h; sessions.append(dict(date=label,hour_utc=int(h),ticks=int(mask.sum()),spread_mean=float(spread[mask].mean()),range_points=float(np.ptp(mid[mask]))))
            for sec in frames:
                dest=run/'features'/f'S{sec}'/f'{label}.parquet'; dest.parent.mkdir(parents=True,exist_ok=True)
                pl.DataFrame(features(t,bid,ask,sec,a.gap_seconds*1000)).write_parquet(dest,compression='zstd')
            coverage.append(dict(date=label,status='processed',error=''))
        except Exception as e:
            coverage.append(dict(date=label,status='error',error=str(e))); print('ERROR:',e,flush=True)
    from datetime import timedelta
    seen={x['date'] for x in coverage}; day=a.start
    while day<a.end:
        if day.isoformat() not in seen: coverage.append(dict(date=day.isoformat(),status='missing_unclassified',error=''))
        day+=timedelta(days=1)
    tables={'daily_statistics':daily,'tick_gaps':gaps,'price_dynamics':velocities,'hourly_statistics':sessions,'data_coverage':coverage}
    for name,rows in tables.items():
        if rows: pl.from_dicts(rows,infer_schema_length=None).write_parquet(run/f'{name}.parquet')
    (run/'plotly.min.js').write_text(get_plotlyjs(),encoding='utf-8')
    charts=[]
    def chart(rows,x,y,title,color=None):
        usable=[r for r in rows if r.get(y) is not None]
        if usable: charts.append(px.line(usable,x=x,y=y,color=color,title=title,markers=True).to_html(full_html=False,include_plotlyjs=False))
    chart(daily,'date','rows','Daily tick count'); chart(daily,'date','invalid','Invalid quotes'); chart(daily,'date','spread_p95','Spread P95 (index points)'); chart(daily,'date','variation_points','Observed quote variation (points)'); chart(daily,'date','max_gap_ms','Largest intraday gap (ms)'); chart(velocities,'date','p95_abs_velocity','Absolute velocity P95 (points/s)','horizon_seconds')
    if sessions: charts.append(px.box(sessions,x='hour_utc',y='ticks',title='Tick frequency by UTC hour').to_html(full_html=False,include_plotlyjs=False))
    import html
    summary=''.join(f'<li>{html.escape(s)}: {sum(r["status"]==s for r in coverage)}</li>' for s in sorted({r['status'] for r in coverage}))
    (run/'market_report.html').write_text('<html><meta charset="utf-8"><script src="plotly.min.js"></script><h1>NasdaqTradingLab — research V1</h1><ul>'+summary+'</ul><p>Missing dates are unclassified; gaps are not necessarily outages. Features are observed buckets only.</p>'+''.join(charts)+'</html>',encoding='utf-8')
    print('Reports:',run); return int(any(r['status']=='error' for r in coverage))
if __name__=='__main__': raise SystemExit(main())
