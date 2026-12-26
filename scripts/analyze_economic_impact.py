import argparse,csv,json,math
from pathlib import Path
from datetime import datetime,timezone,date,timedelta
from zoneinfo import ZoneInfo
from collections import defaultdict
import numpy as np
NY=ZoneInfo('America/New_York')
H=(1,5,15,30,60,300,900)
OFF=(-7200,-3600,-1800,-300,-60,0,60,300,1800,3600,7200)
def day(t): return datetime.fromtimestamp(t/1000,timezone.utc).date()
def clusters(rows):
    g=defaultdict(list)
    for r in rows:
        if r['time_mode']=='0': g[int(r['scheduled_ms'])].append(r)
    return {t:dict(cluster_ms=t,importance=max(int(r['importance']) for r in rs),count=len(rs),codes='|'.join(sorted({r['code'] for r in rs}))) for t,rs in sorted(g.items())}
def window(t,b,a,start,end):
    i,j=np.searchsorted(t,[start,end],side='left')
    if j-i<2 or t[i]-start>min(2000,(end-start)/2) or end-t[j-1]>min(2000,(end-start)/2): return None
    gaps=np.diff(t[i:j]); p=(b[i:j]+a[i:j])/2; s=a[i:j]-b[i:j]
    if gaps.max()>30000:return None
    return dict(rv=float(np.linalg.norm(np.diff(p))),move=float(p[-1]-p[0]),up=float(p.max()-p[0]),down=float(p[0]-p.min()),spread_mean=float(s.mean()),spread_max=float(s.max()),spread_p95=float(np.quantile(s,.95)),spread_p99=float(np.quantile(s,.99)),ticks=len(p),max_gap_ms=int(gaps.max()))
def distance(t,events):
    if not len(events):return np.full(np.shape(t),np.inf)
    i=np.searchsorted(events,t);return np.minimum(abs(t-events[np.clip(i,0,len(events)-1)]),abs(t-events[np.clip(i-1,0,len(events)-1)]))
def write(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        if keys:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def main():
    import polars as pl
    p=argparse.ArgumentParser();p.add_argument('--events',default='reports/economic_v1/events.csv');p.add_argument('--ticks',default='data/raw/live/VantageMarkets-Live_4/NAS100.r/ticks');p.add_argument('--regime',required=True,help='Existing regime features directory');p.add_argument('--start',default='2025-12-01');p.add_argument('--end',default='2026-10-01');p.add_argument('--output',default='reports/economic_impact_v121');a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    with open(a.events,encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    g=clusters(rows); alltimes=np.array(list(g),dtype=np.int64); byday=defaultdict(list)
    for t in g:byday[day(t)].append(t)
    events=[]; controls=[]; alignment=[]; shocks=[]; audit=[]
    start,end=map(date.fromisoformat,(a.start,a.end)); anchors={'nonfarm-payrolls','consumer-price-index-yy','ism-manufacturing-pmi','fed-interest-rate-decision'}
    for n in range((end-start).days):
        d=start+timedelta(days=n); path=Path(a.ticks)/f'year={d.year:04}'/f'month={d.month:02}'/f'day={d.day:02}.parquet'; rf=Path(a.regime)/f'{d}.parquet'
        if not path.exists():audit.append(dict(date=str(d),status='missing_ticks'));continue
        df=pl.read_parquet(path,columns=['time_msc','bid','ask']).filter(pl.col('bid').is_finite() & pl.col('ask').is_finite() & (pl.col('bid')>0)&(pl.col('ask')>=pl.col('bid'))).sort('time_msc',maintain_order=True);t,b,c=(df[k].to_numpy() for k in ('time_msc','bid','ask'))
        def pair(x,h):
            pre=window(t,b,c,x-h*1000,x);post=window(t,b,c,x,x+h*1000)
            if pre is not None and post is not None:return {**{'pre_'+k:v for k,v in pre.items()},**{'post_'+k:v for k,v in post.items()}}
        def context(x):
            z=datetime.fromtimestamp(x/1000,timezone.utc).astimezone(NY);return z.weekday(),z.hour*60+z.minute
        for x in byday[d]:
            for h in H:
                r=pair(x,h)
                if r:events.append({**g[x], 'date':str(d),'weekday':context(x)[0],'minute_ny':context(x)[1],'horizon_s':h,**r})
            if anchors.intersection(g[x]['codes'].split('|')):
                for offset in OFF:
                    r=pair(x+offset*1000,60)
                    if r:alignment.append({**g[x],'offset_s':offset,**r})
        # Controls on exact NY minute and second of historical event clocks, away from all known precise releases.
        clocks={datetime.fromtimestamp(x/1000,timezone.utc).astimezone(NY).time() for x in g if start<=day(x)<end}
        for clock in sorted(clocks):
            x=int(datetime.combine(d,clock,NY).timestamp()*1000)
            if day(x)!=d or distance(x,alltimes)<=3600000:continue
            r=pair(x,60)
            if r:controls.append(dict(control_ms=x,date=str(d),weekday=context(x)[0],minute_ny=context(x)[1],**r))
        if rf.exists():
            f=pl.read_parquet(rf,columns=['available_ms','shock_start']); times=f['available_ms'].to_numpy(); flags=f['shock_start'].fill_null(False).to_numpy().astype(bool);dist=distance(times,alltimes)
            for h in (60,300,900,1800):
                near=dist<=h*1000;shocks.append(dict(date=str(d),radius_s=h,near_seconds=int(near.sum()),far_seconds=int((~near).sum()),near_shocks=int((near&flags).sum()),far_shocks=int((~near&flags).sum())))
        audit.append(dict(date=str(d),status='ok',regime_present=rf.exists(),clusters=len(byday[d])));print(d,flush=True)
    matched=[]
    for e in events:
        if e['horizon_s']!=60:continue
        candidates=[]
        for c in controls:
            if c['weekday']!=e['weekday'] or c['minute_ny']!=e['minute_ny'] or abs((date.fromisoformat(c['date'])-date.fromisoformat(e['date'])).days)>56:continue
            if min(c['pre_rv'],e['pre_rv'])<=0:continue
            v=abs(math.log(c['pre_rv']/e['pre_rv']));s=abs(c['pre_spread_mean']-e['pre_spread_mean']);
            if v<=math.log(2) and s<=.5:candidates.append((v+s,c['control_ms'],c))
        for score,_,c in sorted(candidates,key=lambda x:x[:2])[:3]:matched.append(dict(cluster_ms=e['cluster_ms'],codes=e['codes'],importance=e['importance'],control_ms=c['control_ms'],match_score=score,event_rv=e['post_rv'],control_rv=c['post_rv'],event_pre_rv=e['pre_rv'],control_pre_rv=c['pre_rv']))
    for name,data in [('clusters',list(g.values())),('windows',events),('alignment',alignment),('controls',controls),('matched',matched),('shock_exposure',shocks),('audit_days',audit)]:write(out/(name+'.csv'),data)
    summary=dict(config=vars(a),clusters_in_period=sum(start<=day(x)<end for x in g),valid_60s=sum(e['horizon_s']==60 for e in events),matched_clusters=len({r['cluster_ms'] for r in matched}),point_in_time_verified=False,alignment_diagnostic_only=True,controls_reusable=True);(out/'audit.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':main()
