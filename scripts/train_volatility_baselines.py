"""V1.2B: point forecasts, UTC purged expanding folds, research only."""
import argparse,json,calendar
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression,Ridge,HuberRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
H=(5,15,30,60,120,300,600)
P=[f'past_rv_{h}s' for h in H]; E=[f'ewma_rv_{h}s' for h in H]
C=['seconds_to_next_event','seconds_since_last_event','seconds_to_next_high','next_event_importance','next_event_count']+[f'event_count_next_{h}s' for h in (60,300,900,1800)]
I=[f'hist_post_{k}_q{q}' for k in ('rv','spread_max') for q in (50,90,95,99)]+['hist_n']
def ms(t):return int(pd.Timestamp(t,tz='UTC').timestamp()*1000)
def split(d,month):
    t=pd.Timestamp(month+'-01'); c=t-pd.DateOffset(months=1); e=t+pd.DateOffset(months=1)
    a,b,z=[ms(x) for x in (c,t,e)]; s=d.available_ms; l=d.label_end_ms
    return d[(s<a)&(l<a)],d[(s>=a)&(s<b)&(l<b)],d[(s>=b)&(s<z)&(l<z)]
def temporal(d):
    d=d.copy(); t=pd.to_datetime(d.available_ms,unit='ms',utc=True).dt.tz_convert('America/New_York'); minute=t.dt.hour*60+t.dt.minute
    d['hour_sin']=np.sin(2*np.pi*minute/1440);d['hour_cos']=np.cos(2*np.pi*minute/1440);d['weekday']=t.dt.dayofweek;d['ny_hour']=t.dt.hour;d['minutes_from_open']=minute-570
    return d
T=['hour_sin','hour_cos','weekday','minutes_from_open']
def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p);err=y-p;den=np.sum((y-y.mean())**2)
    return dict(n=len(y),mae=float(np.mean(abs(err))),rmse=float(np.sqrt(np.mean(err**2))),r2=float(1-np.sum(err**2)/den) if den else np.nan,spearman=pd.Series(y).corr(pd.Series(p),method='spearman') if np.std(p)>0 and np.std(y)>0 else np.nan,bias=float(np.mean(p-y)))
def run_fold(d,month,h,limit,proxy):
    ycol=f'rv_{h}s'; past=f'past_rv_{h}s'; ew=f'ewma_rv_{h}s'; strict=f'strict_rv_{h}s'
    parts=split(d,month); counts=[len(x) for x in parts]; tr,ca,te=[x[np.isfinite(x[ycol])&np.isfinite(x[past])&np.isfinite(x[ew])].copy() for x in parts]
    if min(map(len,(tr,ca,te)))<30:raise ValueError(f'Insufficient common rows {month} {h}')
    if limit and len(tr)>limit:tr=tr.sample(limit,random_state=42).sort_values('available_ms')
    y=tr[ycol].to_numpy(); yc=ca[ycol].to_numpy(); yt=te[ycol].to_numpy(); predictions={}; cal={}; settings={}
    def add(name,p,q,setting=None):
        predictions[name]=np.maximum(0,np.asarray(q));cal[name]=metrics(yc,np.maximum(0,np.asarray(p)))['mae'];settings[name]=setting
    def constant(name,v):add(name,np.full(len(ca),v),np.full(len(te),v))
    constant('mean',y.mean());constant('median',np.median(y)); med=tr.groupby('ny_hour')[ycol].median();add('session_median',ca.ny_hour.map(med).fillna(np.median(y)),te.ny_hour.map(med).fillna(np.median(y)))
    add('persistence',ca[past],te[past]);add('ewma',ca[ew],te[ew]); x=tr[past].to_numpy(); positive=x>0; order=np.argsort(y[positive]/x[positive]); ratios=(y[positive]/x[positive])[order]; weights=x[positive][order]; scale=float(ratios[np.searchsorted(np.cumsum(weights),weights.sum()/2)]) if len(ratios) else 1.;add('scaled_persistence',ca[past]*scale,te[past]*scale,scale)
    def fit(name,cols,factory,params,log=False):
        best=None
        for param in params:
            model=factory(param); model.fit(tr[cols],np.log1p(y) if log else y)
            p=model.predict(ca[cols]);p=np.expm1(p) if log else p; score=np.mean(abs(yc-np.maximum(0,p)))
            if best is None or score<best[0]:best=(score,param,model,p)
        _,param,model,p=best;q=model.predict(te[cols]);add(name,p,np.expm1(q) if log else q,param)
    def linear(m):return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),m)
    fit('har',P,lambda _:linear(LinearRegression()),[0]);fit('log_har',P,lambda _:linear(LinearRegression()),[0],True)
    fit('ridge',P+E+T,lambda a:linear(Ridge(alpha=a)),[1,100]);fit('huber',P+E+T,lambda _:linear(HuberRegressor(max_iter=300)),[0])
    def hgb(loss):return lambda n:HistGradientBoostingRegressor(loss=loss,max_iter=100,max_leaf_nodes=n,learning_rate=.08,early_stopping=False,random_state=42)
    for name,cols in [('hgb_past',P),('hgb_ewma',P+E),('hgb_temporal',P+E+T)]+([('hgb_calendar',P+E+T+C),('hgb_history',P+E+T+C+I)] if proxy else []):fit(name,cols,hgb('absolute_error'),[15,31])
    fit('hgb_mse',P+E+T,hgb('squared_error'),[15,31]);fit('hgb_log',P+E+T,hgb('squared_error'),[15,31],True)
    fit('hgb_q50',P+E+T,lambda n:HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=100,max_leaf_nodes=n,early_stopping=False,random_state=42),[15,31])
    winner=min((k for k in cal if k not in ('hgb_calendar','hgb_history')),key=cal.get); rows=[]; daily=[]
    for subset,mask,target in [('balanced',np.ones(len(te),bool),yt),('strict',np.isfinite(te[strict].to_numpy()),te[strict].to_numpy())]:
        if not mask.any():continue
        base={k:metrics(target[mask],predictions[k][mask])['mae'] for k in ('mean','median','persistence','ewma','har','hgb_temporal')}
        for name,p in predictions.items():
            row=dict(month=month,horizon=h,subset=subset,model=name,selected_technical=name==winner,cal_mae=cal[name],parameter=settings[name],**metrics(target[mask],p[mask]));row.update({f'skill_{k}':1-row['mae']/v if v else np.nan for k,v in base.items()});rows.append(row)
            dates=pd.to_datetime(te.available_ms.to_numpy()[mask],unit='ms',utc=True).strftime('%Y-%m-%d'); errors=pd.DataFrame({'date':dates,'ae':abs(target[mask]-p[mask]),'se':(target[mask]-p[mask])**2});
            for date,g in errors.groupby('date'):daily.append(dict(month=month,horizon=h,subset=subset,model=name,date=date,n=len(g),sum_ae=g.ae.sum(),sum_se=g.se.sum()))
    return rows,daily,dict(month=month,horizon=h,raw_train=counts[0],raw_cal=counts[1],raw_test=counts[2],train=len(tr),cal=len(ca),test=len(te),selected_technical=winner)
def main():
    import polars as pl
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--horizons',type=int,nargs='+',default=[60],choices=H);p.add_argument('--months',nargs='+',default=[f'2026-{m:02}' for m in range(3,10)]);p.add_argument('--threads',type=int,default=6);p.add_argument('--max-train',type=int,default=0);p.add_argument('--calendar-proxy',action='store_true');a=p.parse_args()
    if a.threads<1 or a.max_train<0 or any(m not in [f'2026-{i:02}' for i in range(3,10)] for m in a.months):p.error('Invalid research range or limits')
    cfg=json.loads((a.source/'config.json').read_text()); assert cfg['version']=='1.2A.4'; assert set(P+E)<=set(cfg['market_feature_allowlist'])
    if a.calendar_proxy and not set(C+I)<=set(cfg['economic_proxy_allowlist']):raise ValueError('Missing economic allowlist')
    cols=['available_ms','label_end_ms']+P+E+([*C,*I] if a.calendar_proxy else [])+[f'{k}_{h}s' for h in set(a.horizons) for k in ('rv','strict_rv')]; frames=[]
    for f in sorted((a.source/'market').glob('????-??-??.parquet')):
        if not '2025-12-01'<=f.stem<'2026-10-01':continue
        q=pl.read_parquet(f,columns=cols);frames.append(pd.DataFrame(q.to_dict(as_series=False)))
    d=pd.concat(frames,ignore_index=True);del frames
    if d.available_ms.duplicated().any() or not pd.api.types.is_integer_dtype(d.available_ms) or not pd.api.types.is_integer_dtype(d.label_end_ms) or (d.available_ms<10**12).any() or (d.label_end_ms<d.available_ms+600000).any():raise ValueError('Invalid keys or label boundaries')
    d=temporal(d.replace([np.inf,-np.inf],np.nan));a.output.mkdir(parents=True,exist_ok=False); rows=[];daily=[];audit=[]
    with threadpool_limits(limits=a.threads):
        for h in a.horizons:
            for m in a.months:
                r,b,c=run_fold(d,m,h,a.max_train,a.calendar_proxy);rows+=r;daily+=b;audit.append(c);pd.DataFrame(rows).to_csv(a.output/'metrics.csv',index=False);pd.DataFrame(daily).to_csv(a.output/'daily_errors.csv',index=False);pd.DataFrame(audit).to_csv(a.output/'folds.csv',index=False);print(c,flush=True)
    (a.output/'config.json').write_text(json.dumps({**vars(a),'research_only':True,'point_in_time_verified':False,'source_config':cfg},default=str,indent=2))
if __name__=='__main__':main()
