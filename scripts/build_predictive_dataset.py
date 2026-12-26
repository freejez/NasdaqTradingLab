"""Research dataset V1.2A.4; UTC milliseconds, points, no live trading."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from predictive_quality_core import dense_shocks,shock_label,accepted,H,POLICIES

def build(t,b,a,s,policy='balanced'):
    if not len(t) or np.any(np.diff(t)<0): raise ValueError('Empty or unsorted ticks')
    if s%1000: raise ValueError('Signal not on completed-second grid')
    mid=(b+a)/2; bad=np.r_[0,np.cumsum(~np.isfinite(b)|~np.isfinite(a)|(b<=0)|(a<b))]; gaps=np.r_[0,np.cumsum(np.diff(t)>30000)]
    def window(x,h,pol):
        g=x+np.arange(h+1)*1000;k=np.searchsorted(t,g,side='left')-1
        if k[0]<0 or g[-1]>t[-1]:return None
        l,r=k[0],k[-1];age=g-t[k]
        if bad[r+1]!=bad[l] or gaps[r]!=gaps[l] or not accepted(age,*POLICIES[pol]):return None
        return k,mid[k]
    return window,bad,gaps

def day(t,b,a,signals,policy):
    rt,rf,rs=dense_shocks(t,b,a); market=[]; execution=[]
    # Arrays and prefix sums shared by all signals.
    window,bad,gaps=build(t,b,a,int(signals[0]),policy)
    for s in signals:
        s=int(s);m={'available_ms':s,'label_end_ms':s+600000}; e=int(np.searchsorted(t,s+200)); er=[{'available_ms':s,'side':side,'entry_ms':int(t[e]) if e<len(t) and t[e]-s<=2000 else None,'label_end_ms':s+602000} for side in (1,-1)]
        for h in H:
            suffix=f'_{h}s';p=window(s-h*1000,h,policy);f=window(s,h,policy);strict=window(s,h,'strict')
            m['past_rv'+suffix]=np.linalg.norm(np.diff(p[1])) if p is not None else np.nan
            m['ewma_rv'+suffix]=np.sqrt(h*np.average(np.diff(p[1])**2,weights=np.exp(np.linspace(-4,0,h)))) if p is not None else np.nan
            m['valid_rv'+suffix]=f is not None;m['strict_rv'+suffix]=np.linalg.norm(np.diff(strict[1])) if strict is not None else np.nan
            for key in ('rv','market_return','up','down','spread_max','spread_p95'):m[key+suffix]=np.nan
            if f is not None:
                k,v=f;l,r=k[0],k[-1]+1;delta=(b[l:r]+a[l:r])/2-v[0];sp=a[l:r]-b[l:r]
                m.update({key+suffix:float(val) for key,val in zip(('rv','market_return','up','down','spread_max','spread_p95'),(np.linalg.norm(np.diff(v)),v[-1]-v[0],max(0,delta.max()),max(0,-delta.min()),sp.max(),np.quantile(sp,.95)))})
            m['shock'+suffix]=shock_label(rt,rf,rs,s,h)
            for row in er:
                for key in ('net_return','mfe','mae'):row[key+suffix]=np.nan
                row['valid_execution'+suffix]=False
                if row['entry_ms'] is None:continue
                end=int(t[e])+h*1000;r=int(np.searchsorted(t,end,side='right'))-1
                if end>t[-1] or r<e or end-t[r]>2000 or bad[r+1]!=bad[e] or gaps[r]!=gaps[e]:continue
                pnl=(b[e:r+1]-a[e] if row['side']==1 else b[e]-a[e:r+1])-1.
                row.update({'net_return'+suffix:float(pnl[-1]),'mfe'+suffix:float(max(0,pnl.max())),'mae'+suffix:float(max(0,-pnl.min())),'valid_execution'+suffix:True})
        f=window(s,1,policy);m['spread_max_1s']=float(np.max(a[f[0][0]:f[0][-1]+1]-b[f[0][0]:f[0][-1]+1])) if f is not None else np.nan
        market.append(m);execution.extend(er)
    return market,execution

def main():
    import polars as pl
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--economic',type=Path);p.add_argument('--calendar-proxy',action='store_true');p.add_argument('--ticks',type=Path,default=Path('data/raw/live/VantageMarkets-Live_4/NAS100.r/ticks'));p.add_argument('--output',type=Path,required=True);p.add_argument('--start',default='2025-12-01');p.add_argument('--end',default='2026-10-01');p.add_argument('--limit-per-day',type=int,default=0);p.add_argument('--policy',choices=POLICIES,default='balanced');a=p.parse_args()
    if not '2025-12-01'<=a.start<a.end<='2026-10-01' or a.limit_per_day<0 or (a.calendar_proxy and not a.economic):p.error('Invalid dates, limit or calendar source')
    a.output.mkdir(parents=True,exist_ok=False)
    for k in ('market','execution'): (a.output/k).mkdir()
    audit=[]; features=['available_ms']+[f'{k}_{h}s' for h in H for k in ('past_rv','ewma_rv')]; economic=[]
    for f in sorted(a.source.glob('????-??-??/targets.parquet')):
        d=f.parent.name
        if not a.start<=d<a.end:continue
        v=pl.read_parquet(f);s=np.unique(v['available_ms'].to_numpy());total=len(s)
        if not np.issubdtype(s.dtype,np.integer) or np.any(s%1000) or np.any(s<10**12):raise ValueError('Expected UTC integer milliseconds on second grid')
        if a.limit_per_day and total>a.limit_per_day:s=np.sort(np.random.default_rng(42).choice(s,a.limit_per_day,replace=False))
        if not len(s):continue
        y,m,dd=d.split('-');q=pl.read_parquet(a.ticks/f'year={y}/month={m}/day={dd}.parquet',columns=['time_msc','bid','ask']).sort('time_msc',maintain_order=True);t,b,ask=[q[k].to_numpy() for k in ('time_msc','bid','ask')]
        if not np.issubdtype(t.dtype,np.integer) or np.any(t<10**12):raise ValueError('Invalid tick timestamp units')
        mr,ex=day(t,b,ask,s,a.policy);mf=pl.DataFrame(mr);ef=pl.DataFrame(ex)
        # Preserve original barrier outcomes separately, not as features.
        cols=[c for c in v.columns if c.startswith(tuple(f'b{i}_' for i in range(1,7))) or c in ('available_ms','side','atr_60','label_end_ms')];v=v.select(cols).rename({'label_end_ms':'legacy_label_end_ms'});ef=ef.join(v,on=['available_ms','side'],how='left',validate='1:1')
        if a.calendar_proxy:
            c=pl.read_parquet(a.economic/f'{d}.parquet');economic=[k for k in c.columns if k.startswith(('seconds_to_','seconds_since_','event_count_next_','next_event_','hist_','calendar_'))];c=c.select(['available_ms']+economic).unique();mf=mf.join(c,on='available_ms',how='left',validate='1:1')
        mf.write_parquet(a.output/'market'/f'{d}.parquet');ef.write_parquet(a.output/'execution'/f'{d}.parquet')
        row={'date':d,'input_unique':total,'market_rows':mf.height,'execution_rows':ef.height}
        for h in H:
            for k,frame in [('rv',mf),('strict_rv',mf),('past_rv',mf),('shock',mf),('net_return',ef)]:row[f'{k}_{h}s_valid']=int(np.isfinite(frame[f'{k}_{h}s'].to_numpy()).sum())
            row[f'shock_{h}s_positive']=int((mf[f'shock_{h}s']==1).sum())
        audit.append(row);pl.DataFrame(audit).write_csv(a.output/'audit.csv');print(row,flush=True)
    if not audit:raise RuntimeError('No partitions')
    (a.output/'config.json').write_text(json.dumps({**vars(a),'version':'1.2A.4','research_only':True,'point_in_time_verified':False,'market_feature_allowlist':features,'economic_proxy_allowlist':economic,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},default=str,indent=2))
if __name__=='__main__':main()
