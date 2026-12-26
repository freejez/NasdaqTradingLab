"""Research-only sensitivity audit; never use future quality as model inputs."""
import argparse,json
from pathlib import Path
import numpy as np
H=(5,15,30,60,120,300,600)
POLICIES={'strict':(2000,1.),'strict5':(5000,1.),'balanced':(5000,.99),'flexible':(10000,.95)}

def grid_quality(t,b,a,s,h):
    g=s+np.arange(h+1)*1000;k=np.searchsorted(t,g,side='right')-1
    if not len(t) or k[0]<0 or g[-1]>t[-1]:return None,'boundary'
    l,r=k[0],k[-1]+1
    if np.any(~np.isfinite(b[l:r])|~np.isfinite(a[l:r])|(b[l:r]<=0)|(a[l:r]<b[l:r])):return None,'invalid_quote'
    gap=int(np.max(np.diff(t[l:r]),initial=0));age=g-t[k]
    if gap>30000:return None,'gap'
    mid=(b[k]+a[k])/2
    return (age,gap,float(np.linalg.norm(np.diff(mid)))),'ok'

def accepted(age,limit,coverage):
    return bool(age[0]<=limit and age[-1]<=limit and age.max()<=10000 and np.mean(age<=limit)>=coverage)

def dense_shocks(t,b,a):
    # Reproduce V1 completed-second grid, including seconds with no new tick.
    ok=np.isfinite(b)&np.isfinite(a)&(b>0)&(a>=b);t=t[ok];mid=(b[ok]+a[ok])/2
    if not len(t):return np.array([],dtype=np.int64),np.array([],dtype=np.int64),np.array([],dtype=np.int64)
    sec=t//1000; ends=np.r_[np.flatnonzero(np.diff(sec))+1,len(t)]-1; starts=np.r_[0,ends[:-1]+1]
    cuts=np.r_[0,np.flatnonzero(t[starts[1:]]-t[ends[:-1]]>30000)+1,len(ends)]
    times=[];flags=[];segments=[]
    for seg,(l,r) in enumerate(zip(cuts[:-1],cuts[1:])):
        g=np.arange(sec[ends[l]],sec[ends[r-1]]+1);k=np.searchsorted(sec[ends[l:r]],g,side='right')-1;p=mid[ends[l:r][k]]
        active=np.zeros(len(g),bool);active[60:]=np.abs(p[60:]-p[:-60])>=75
        onset=active & ~np.r_[False,active[:-1]]
        # Exclude warmup, including first velocity observation whose previous state is unknown.
        times.append((g[61:]+1)*1000);flags.append(onset[61:]);segments.append(np.full(len(g[61:]),seg))
    return np.concatenate(times),np.concatenate(flags).astype(bool),np.concatenate(segments)

def shock_label(times,flags,segments,s,h):
    l,r=np.searchsorted(times,[s,s+h*1000],side='right');g=times[l:r]
    if len(g)!=h or g[0]!=s+1000 or g[-1]!=s+h*1000 or np.any(np.diff(g)!=1000) or segments[l]!=segments[r-1]:return np.nan
    return float(np.any(flags[l:r]))

def main():
    import polars as pl
    p=argparse.ArgumentParser();p.add_argument('--source',required=True,type=Path);p.add_argument('--regime',required=True,type=Path);p.add_argument('--ticks',type=Path,default=Path('data/raw/live/VantageMarkets-Live_4/NAS100.r/ticks'));p.add_argument('--output',required=True,type=Path);p.add_argument('--start',default='2025-12-01');p.add_argument('--end',default='2026-10-01');p.add_argument('--limit-per-day',type=int,default=0);a=p.parse_args()
    if not '2025-12-01'<=a.start<a.end<='2026-10-01' or a.limit_per_day<0:p.error('Invalid dates or limit')
    a.output.mkdir(parents=True,exist_ok=False);audit=[];days=[]
    for f in sorted(a.source.glob('????-??-??/targets.parquet')):
        d=f.parent.name
        if not a.start<=d<a.end:continue
        y,m,dd=d.split('-');q=pl.read_parquet(a.ticks/f'year={y}/month={m}/day={dd}.parquet',columns=['time_msc','bid','ask']).sort('time_msc',maintain_order=True);t,b,ask=[q[k].to_numpy() for k in ('time_msc','bid','ask')]
        v=pl.read_parquet(f,columns=['available_ms']);s=np.unique(v['available_ms'].to_numpy());total=len(s)
        if a.limit_per_day and total>a.limit_per_day:s=np.sort(np.random.default_rng(42).choice(s,a.limit_per_day,replace=False))
        rt,rf,rs=dense_shocks(t,b,ask);old=pl.read_parquet(a.regime/f'{d}.parquet',columns=['available_ms','shock_start']).sort('available_ms');ot=old['available_ms'].to_numpy();of=old['shock_start'].cast(pl.Boolean).fill_null(False).to_numpy();idx=np.searchsorted(rt,ot);ok=idx<len(rt);ok[ok]=rt[idx[ok]]==ot[ok];days.append(dict(date=d,unique_signals=total,sampled=len(s),ticks=len(t),first_tick_ms=int(t[0]) if len(t) else None,last_tick_ms=int(t[-1]) if len(t) else None,max_daily_gap_ms=int(np.max(np.diff(t),initial=0)),old_shocks=int(of.sum()),dense_shocks=int(rf.sum()),comparable_regime_rows=int(ok.sum()),flag_disagreements=int(np.sum(of[ok]!=rf[idx[ok]]))))
        rows=[]
        for x in s:
            for h in H:
                z,reason=grid_quality(t,b,ask,x,h);row=dict(available_ms=int(x),horizon=h,reason=reason,shock_dense=shock_label(rt,rf,rs,x,h));l,r=np.searchsorted(ot,[x,x+h*1000],side='right');row['shock_old_count_valid']=bool(r-l==h)
                for name,(limit,cov) in POLICIES.items():row[name]=False if z is None else accepted(z[0],limit,cov)
                if z is not None:
                    age,gap,rv=z;row.update(quote_age_mean_ms=float(age.mean()),quote_age_max_ms=int(age.max()),quote_age_p95_ms=float(np.percentile(age,95)),grid_coverage_ratio=float(np.mean(age<=2000)),stale_quote_ratio=float(np.mean(age>2000)),max_tick_gap_ms=gap,rv_candidate=rv)
                rows.append(row)
        frame=pl.DataFrame(rows,infer_schema_length=None);frame.write_parquet(a.output/f'{d}.parquet',compression='zstd')
        for h in H:
            sub=[r for r in rows if r['horizon']==h];audit.append(dict(date=d,horizon=h,n=len(sub),**{k:sum(r[k] for r in sub) for k in POLICIES},shock_old_count_valid=sum(r['shock_old_count_valid'] for r in sub),shock_dense_valid=sum(np.isfinite(r['shock_dense']) for r in sub),shock_dense_positive=sum(r['shock_dense']==1 for r in sub),**{k:sum(r['reason']==k for r in sub) for k in ('boundary','invalid_quote','gap')}))
        pl.DataFrame(audit).write_csv(a.output/'audit.csv');pl.DataFrame(days).write_csv(a.output/'audit_days.csv');print(d,len(s),flush=True)
    if not audit:raise RuntimeError('No targets')
    (a.output/'config.json').write_text(json.dumps({**vars(a),'policies':POLICIES,'research_only':True,'unit':'unique signal, not side','dense_shock':'experimental completed-second onset, 61-second warmup'},default=str,indent=2))
if __name__=='__main__':main()
