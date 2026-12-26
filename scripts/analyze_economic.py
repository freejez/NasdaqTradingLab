import argparse, csv, json, math
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import numpy as np

def utc_ms(s, zone):
    d=datetime.strptime(s,'%Y.%m.%d %H:%M:%S')
    a=d.replace(tzinfo=zone,fold=0); b=d.replace(tzinfo=zone,fold=1)
    if a.utcoffset()!=b.utcoffset(): raise ValueError(f'Ambiguous/nonexistent server time: {s}')
    return int(a.timestamp()*1000)

def number(s):
    try:
        v=float(s); return v if math.isfinite(v) else None
    except (ValueError,TypeError): return None

def study(t,bid,ask,event):
    mid=(bid+ask)/2; out=[]
    for seconds in (1,5,15,30,60,300,900,1800,3600):
        for phase in ('pre','post'):
            a,b=(event-seconds*1000,event) if phase=='pre' else (event,event+seconds*1000)
            i=np.searchsorted(t,a,side='left'); j=np.searchsorted(t,b,side='left')
            if j-i<2 or t[i]-a>2000 or b-t[j-1]>2000 or np.diff(t[i:j]).max()>30000: continue
            p=mid[i:j]; out.append(dict(phase=phase,horizon_s=seconds,move=float(p[-1]-p[0]),range_points=float(np.ptp(p)),rv=float(np.sqrt(np.sum(np.diff(p)**2))),spread_mean=float(np.mean(ask[i:j]-bid[i:j])),ticks=int(j-i)))
    return out

def main():
    import polars as pl
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--server-zone',required=True);p.add_argument('--ticks',default='data/raw/live/VantageMarkets-Live_4/NAS100.r/ticks');p.add_argument('--start',default='2025-12-01');p.add_argument('--end',default='2026-10-01');p.add_argument('--output',default='reports/economic_v1');a=p.parse_args()
    zone=ZoneInfo(a.server_zone); out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    rows=[]; seen=set(); duplicates=0
    with open(a.csv,encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            key=(r['value_id'],r['revision'])
            if key in seen: duplicates+=1;continue
            seen.add(key);r['scheduled_ms']=utc_ms(r['server_time'],zone)
            for k in ('actual','forecast','previous','revised_previous'):r[k]=number(r[k])
            r['surprise_retrospective']=None if r['actual'] is None or r['forecast'] is None else r['actual']-r['forecast']
            r['available_ms']=None;rows.append(r)
    if not rows: raise ValueError('Empty calendar')
    pl.DataFrame(rows,infer_schema_length=None).write_csv(out/'events.csv')
    results=[]; missing=0; cache={}
    for r in sorted(rows,key=lambda x:x['scheduled_ms']):
        if not (a.start <= datetime.fromtimestamp(r['scheduled_ms']/1000,timezone.utc).date().isoformat() < a.end):continue
        if r['time_mode']!='0':continue # exact scheduled time only
        d=datetime.fromtimestamp(r['scheduled_ms']/1000,timezone.utc); path=Path(a.ticks)/f'year={d.year:04}'/f'month={d.month:02}'/f'day={d.day:02}.parquet'
        if not path.exists():missing+=1;continue
        if path not in cache:
            df=pl.read_parquet(path,columns=['time_msc','bid','ask']).filter((pl.col('bid')>0)&(pl.col('ask')>=pl.col('bid'))).sort('time_msc');cache={path:tuple(df[c].to_numpy() for c in ('time_msc','bid','ask'))}
        for x in study(*cache[path],r['scheduled_ms']):results.append({**{k:r[k] for k in ('value_id','event_id','name','importance','scheduled_ms','surprise_retrospective')},**x})
    if results:
        df=pl.DataFrame(results,infer_schema_length=None);df.write_csv(out/'event_windows.csv');df.group_by('event_id','name','phase','horizon_s').agg(pl.len().alias('n'),pl.col('move').mean(),pl.col('range_points').median(),pl.col('rv').median(),pl.col('spread_mean').mean()).write_csv(out/'event_summary.csv')
    audit=dict(events=len(rows),duplicates=duplicates,missing_tick_days=missing,windows=len(results),server_zone=a.server_zone,point_in_time_verified=False,exact_time_mode_events=sum(r['time_mode']=='0' for r in rows));(out/'audit.json').write_text(json.dumps(audit,indent=2));print(audit)
if __name__=='__main__':main()
