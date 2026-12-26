"""Research-only economic context and multi-horizon targets. All times Unix UTC ms."""
import argparse,csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
H=(5,15,30,60,120,300,600)

def read(p):
    with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def context(times,clusters,windows,proxy=False):
    n=len(times); out={'calendar_verified':np.zeros(n,dtype=np.int8),'calendar_proxy':np.full(n,int(proxy),dtype=np.int8)}
    # Historical export has no point-in-time schedule snapshots. Strict mode masks it.
    ev=np.array(sorted(clusters),dtype=np.int64) if proxy else np.array([],dtype=np.int64)
    i=np.searchsorted(ev,times,side='left'); j=np.searchsorted(ev,times,side='right')-1
    def delta(idx,sign):
        a=np.full(n,np.nan); ok=(idx>=0)&(idx<len(ev)); a[ok]=sign*(ev[idx[ok]]-times[ok])/1000;return a
    out['seconds_to_next_event']=delta(i,1);out['seconds_since_last_event']=delta(j,-1)
    high=np.array([t for t in ev if int(clusters[t]['importance'])==3],dtype=np.int64)
    k=np.searchsorted(high,times); v=np.full(n,np.nan);ok=k<len(high);v[ok]=(high[k[ok]]-times[ok])/1000;out['seconds_to_next_high']=v
    for h in (60,300,900,1800):out[f'event_count_next_{h}s']= (np.searchsorted(ev,times+h*1000,side='right')-i).astype(float) if proxy else np.full(n,np.nan)
    for key in ('importance','count'):
        v=np.full(n,np.nan);ok=i<len(ev);v[ok]=np.array([int(clusters[t][key]) for t in ev])[i[ok]];out['next_event_'+key]=v
    # Past completed windows only; use global fallback if fewer than 5 same-code observations.
    hist=sorted((int(r['cluster_ms'])+60000,r) for r in windows if int(r['horizon_s'])==60) if proxy else []
    bycode=defaultdict(list); global_rows=[]; p=0
    for metric in ('post_rv','post_spread_max'):
        for q in (50,90,95,99):out[f'hist_{metric}_q{q}']=np.full(n,np.nan)
    out['hist_n']=np.zeros(n,dtype=np.int32)
    # Update only at history completion or next event change.
    cuts=np.unique(np.r_[0,n,np.searchsorted(times,[t for t,_ in hist],side='right'),np.flatnonzero(np.diff(i))+1])
    for l,r in zip(cuts[:-1],cuts[1:]):
        while p<len(hist) and hist[p][0]<times[l]:
            row=hist[p][1];global_rows.append(row);bycode[row['codes']].append(row);p+=1
        rows=bycode[clusters[ev[i[l]]]['codes']] if i[l]<len(ev) else []
        if len(rows)<5:rows=global_rows
        out['hist_n'][l:r]=len(rows)
        if len(rows)>=5:
            for metric in ('post_rv','post_spread_max'):
                for q,val in zip((50,90,95,99),np.percentile([float(x[metric]) for x in rows],[50,90,95,99])):out[f'hist_{metric}_q{q}'][l:r]=val
    return out

def labels(t,b,a,signals,sides,shock_times,regime_times=None):
    """Strict as-of 1s grid RV, tick spread/excursions; missing horizons stay NaN."""
    n=len(signals); out={}
    for h in H:
        for key in ('rv','market_return','past_rv','mfe','mae','net_return','spread_max','spread_p95','shock'):
            out[f'{key}_{h}s']=np.full(n,np.nan)
    out['new_label_end_ms']=signals+602000
    mid=(b+a)/2; valid=np.isfinite(b)&np.isfinite(a)&(b>0)&(a>=b)
    bad=np.r_[0,np.cumsum(~valid)]; gaps=np.r_[0,0,np.cumsum(np.diff(t)>30000)]
    def grid(x,h):
        g=x+np.arange(h+1)*1000;k=np.searchsorted(t,g,side='right')-1
        if k[0]<0 or g[-1]>t[-1] or np.any(g-t[k]>2000) or bad[k[-1]+1]-bad[k[0]] or gaps[k[-1]+1]-gaps[k[0]+1]:return None
        return mid[k]
    for z,(s,side) in enumerate(zip(signals,sides)):
        e=np.searchsorted(t,s+200)
        for h in H:
            p=grid(s,h); past=grid(s-h*1000,h)
            if past is not None:out[f'past_rv_{h}s'][z]=np.linalg.norm(np.diff(past))
            if p is not None:
                out[f'rv_{h}s'][z]=np.linalg.norm(np.diff(p));out[f'market_return_{h}s'][z]=p[-1]-p[0]
                l,r=np.searchsorted(t,[s,s+h*1000],side='right');sp=a[l:r]-b[l:r]
                if len(sp):out[f'spread_max_{h}s'][z]=sp.max();out[f'spread_p95_{h}s'][z]=np.quantile(sp,.95)
                if shock_times is not None and (regime_times is None or np.searchsorted(regime_times,s+h*1000,side='right')-np.searchsorted(regime_times,s,side='right')==h):out[f'shock_{h}s'][z]=float(np.searchsorted(shock_times,s+h*1000,side='right')>np.searchsorted(shock_times,s,side='right'))
            if e>=len(t) or t[e]-s>2000 or grid(t[e],h) is None:continue
            r=np.searchsorted(t,t[e]+h*1000,side='right'); pnl=(b[e:r]-a[e] if side==1 else b[e]-a[e:r])-1.
            out[f'mfe_{h}s'][z]=max(0,pnl.max());out[f'mae_{h}s'][z]=max(0,-pnl.min());out[f'net_return_{h}s'][z]=pnl[-1]
    return out

def main():
    import polars as pl
    p=argparse.ArgumentParser();p.add_argument('--source',required=True,type=Path);p.add_argument('--regime',required=True,type=Path);p.add_argument('--impact',type=Path,default=Path('reports/economic_impact_v121'));p.add_argument('--ticks',type=Path,default=Path('data/raw/live/VantageMarkets-Live_4/NAS100.r/ticks'));p.add_argument('--output',type=Path,default=Path('reports/economic_context_v122'));p.add_argument('--start',default='2025-12-01');p.add_argument('--end',default='2026-10-01');p.add_argument('--limit-per-day',type=int,default=0);p.add_argument('--calendar-proxy',action='store_true');a=p.parse_args()
    if not '2025-12-01'<=a.start<a.end<='2026-10-01' or a.limit_per_day<0:p.error('Invalid or reserved dates')
    a.output.mkdir(parents=True,exist_ok=False); clusters={int(r['cluster_ms']):r for r in read(a.impact/'clusters.csv')}; windows=read(a.impact/'windows.csv');audit=[]
    for f in sorted(a.source.glob('????-??-??/targets.parquet')):
        d=f.parent.name
        if not a.start<=d<a.end:continue
        y,m,dd=d.split('-');v=pl.read_parquet(f,columns=['available_ms','side','label_end_ms']);total=v.height
        if a.limit_per_day and total>a.limit_per_day:v=v.sample(n=a.limit_per_day,seed=42)
        v=v.sort(['available_ms','side']);s=v['available_ms'].to_numpy();side=v['side'].to_numpy();q=pl.read_parquet(a.ticks/f'year={y}/month={m}/day={dd}.parquet',columns=['time_msc','bid','ask']).sort('time_msc',maintain_order=True);t,b,ask=[q[k].to_numpy() for k in ('time_msc','bid','ask')]
        rf=a.regime/f'{d}.parquet'; shocks=None; regime_times=None
        if rf.exists():
            r = pl.read_parquet(
                rf,
                columns=["available_ms", "shock_start"]
            )

            regime_times = np.sort(
                r["available_ms"].to_numpy()
            )

            shocks = np.sort(
                r.filter(
                    pl.col("shock_start")
                    .cast(pl.Boolean)
                    .fill_null(False)
                )["available_ms"].to_numpy()
            )
            #r=pl.read_parquet(rf,columns=['available_ms','shock_start']);regime_times=np.sort(r['available_ms'].to_numpy());shocks=np.sort(r.filter(pl.col('shock_start').fill_null(False))['available_ms'].to_numpy())
            
        c=context(s,clusters,windows,a.calendar_proxy);lab=labels(t,b,ask,s,side,shocks,regime_times);result=v.hstack(pl.DataFrame({**c,**lab}));result.write_parquet(a.output/f'{d}.parquet',compression='zstd');row={'date':d,'input':total,'saved':len(s),'shock_source':rf.exists(),**{k:int(np.isfinite(x).sum()) for k,x in lab.items()}};audit.append(row);print(row,flush=True)
    if not audit:raise RuntimeError('No temporal targets found')
    pl.DataFrame(audit).write_csv(a.output/'audit.csv');(a.output/'config.json').write_text(json.dumps({**vars(a),'point_in_time_verified':False,'research_only':True},default=str,indent=2))
if __name__=='__main__':main()
