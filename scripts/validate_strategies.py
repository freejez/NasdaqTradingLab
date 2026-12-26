import argparse,csv,json,sys
from pathlib import Path
from datetime import date,datetime,timezone
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import polars as pl
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from research.validation import day,bootstrap

def worker(job):
    d,f,c,reps=job
    df=pl.read_parquet(f,columns=['time_msc','bid','ask']); t,b,a=[df[k].to_numpy() for k in ['time_msc','bid','ask']]
    lo=int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp()*1000)
    if not len(t) or np.any((t<lo)|(t>=lo+86400000)): raise ValueError(f'Invalid partition {f}')
    tr,be=day(t,b,a,c,42+date.fromisoformat(d).toordinal(),reps)
    return d,[dict(date=d,**r) for r in tr],[dict(date=d,**r) for r in be]

def write(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--start',required=True,type=date.fromisoformat);p.add_argument('--end',required=True,type=date.fromisoformat);p.add_argument('--workers',type=int,default=2);p.add_argument('--replicates',type=int,default=100);p.add_argument('--source',type=Path,default=ROOT/'data/raw/live/VantageMarkets-Live_4/NAS100.r');a=p.parse_args()
    if a.start>=a.end or min(a.workers,a.replicates)<1:p.error('Invalid parameters')
    c=json.loads((ROOT/'candidate_strategies.json').read_text()); jobs=[]
    for f in sorted((a.source/'ticks').glob('year=*/month=*/day=*.parquet')):
        d=date(int(f.parent.parent.name[5:]),int(f.parent.name[6:]),int(f.stem[4:]))
        if a.start<=d<a.end:jobs.append((str(d),f,c,a.replicates))
    if not jobs:p.error('No partitions')
    run=ROOT/'reports'/f'validation_{a.start}_{a.end}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}';run.mkdir(parents=True)
    (run/'config.json').write_text(json.dumps(dict(args=vars(a),candidates=c,latency_ms=200,slippage=.25,commission=.5,seed=42),default=str,indent=2))
    tr=[];be=[];dates=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for d,t,b in pool.map(worker,jobs):
            dates.append(d);tr.extend(t);be.extend(b);print(d,len(t),flush=True)
    fields=['date','candidate','signal_ms','entry_ms','exit_ms','pnl','reason'];write(run/'trade_history.csv',tr,fields)
    if tr:pl.DataFrame(tr).write_parquet(run/'trade_history.parquet')
    write(run/'random_benchmark.csv',be,['date','candidate','replicate','signal_ms','pnl','actual'])
    daily=[];monthly=[];summary=[];equity=[];mc=[]
    for cand in c:
        cid=cand['id']; alltr=sorted([r for r in tr if r['candidate']==cid],key=lambda r:r['entry_ms']); accepted=[];last=-1
        for r in alltr:
            if r['entry_ms']>last:accepted.append(r);last=r['exit_ms']
        vals=[];cum=0;peak=0;dd=0
        for d in dates:
            v=[r['pnl'] for r in accepted if r['date']==d]; raw=[r['pnl'] for r in alltr if r['date']==d]; vals.append(sum(v));daily.append(dict(candidate=cid,date=d,n=len(v),pnl=sum(v),raw_n=len(raw),raw_pnl=sum(raw)))
        for r in accepted:
            cum+=r['pnl'];peak=max(peak,cum);dd=max(dd,peak-cum);equity.append(dict(candidate=cid,exit_ms=r['exit_ms'],equity_points=cum,drawdown_points=peak-cum))
        for m in sorted(set(d[:7] for d in dates)):
            rr=[r for r in daily if r['candidate']==cid and r['date'].startswith(m)];monthly.append(dict(candidate=cid,month=m,n=sum(r['n'] for r in rr),pnl=sum(r['pnl'] for r in rr)))
        boot=bootstrap(vals,np.random.default_rng(42));mc.extend(dict(candidate=cid,replicate=i,pnl=float(v)) for i,v in enumerate(boot)); v=np.array([r['pnl'] for r in accepted]); controls=[r for r in be if r['candidate']==cid]; diffs=[r['actual']-r['pnl'] for r in controls]
        summary.append(dict(candidate=cid,raw_n=len(alltr),raw_pnl=sum(r['pnl'] for r in alltr),n=len(v),pnl=float(v.sum()),expectancy=float(v.mean()) if len(v) else None,profit_factor=float(v[v>0].sum()/-v[v<0].sum()) if np.any(v<0) else None,max_drawdown=dd,bootstrap_p025=float(np.quantile(boot,.025)),bootstrap_p975=float(np.quantile(boot,.975)),matched_difference=float(np.mean(diffs)) if diffs else None,matched_pairs=len(diffs)))
    for name,rows in [('daily_performance',daily),('monthly_performance',monthly),('summary',summary),('equity_curve',equity),('monte_carlo',mc),('candidate_strategies',c)]:
        if rows:write(run/(name+'.csv'),rows,list(rows[0]))
    import plotly.graph_objects as go
    fig=go.Figure()
    for cand in c:
        r=[x for x in equity if x['candidate']==cand['id']];fig.add_scatter(x=[datetime.fromtimestamp(x['exit_ms']/1000,timezone.utc) for x in r],y=[x['equity_points'] for x in r],name=cand['id'])
    fig.update_layout(title='Non-overlapping trades: cumulative index points');fig.write_html(run/'validation_report.html',include_plotlyjs=True);print(run)
if __name__=='__main__':main()
