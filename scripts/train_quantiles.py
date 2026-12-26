"""V1.2C conditional RV quantiles; research only."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from train_volatility_baselines import H,P,E,T,C,I,split
Q=np.array([.05,.10,.25,.50,.75,.90,.95])
MONTHS=[f'2026-{m:02}' for m in range(3,10)]
def ordered(p):return np.sort(np.maximum(0,p),axis=1)
def pin(y,p):
    e=y[:,None]-p
    return np.maximum(Q*e,(Q-1)*e)
def calibrate(y,p):return np.array([np.quantile(y-p[:,i],q) for i,q in enumerate(Q)])
def temporal(d):
    t=pd.to_datetime(d.available_ms,unit='ms',utc=True).dt.tz_convert('America/New_York'); minute=t.dt.hour*60+t.dt.minute
    return d.assign(hour_sin=np.sin(2*np.pi*minute/1440),hour_cos=np.cos(2*np.pi*minute/1440),weekday=t.dt.day_of_week,ny_hour=t.dt.hour,minutes_from_open=minute-570)
def evaluate(y,p):
    loss=pin(y,p); out=[]
    for i,q in enumerate(Q):out.append(dict(quantile=q,pinball=loss[:,i].mean(),coverage=(y<=p[:,i]).mean(),coverage_lt=(y<p[:,i]).mean()))
    intervals=[]
    for i,j in [(0,6),(1,5),(2,4)]:
        lo,hi=p[:,i],p[:,j]; alpha=2*Q[i]; width=hi-lo
        score=width+2/alpha*(np.maximum(lo-y,0)+np.maximum(y-hi,0))
        intervals.append(dict(level=1-alpha,coverage=((y>=lo)&(y<=hi)).mean(),width=width.mean(),interval_score=score.mean()))
    return out,intervals

def fold(d,m,h,limit,proxy,linear_limit):
    target=f'rv_{h}s'; past=f'past_rv_{h}s'; strict=f'strict_rv_{h}s'
    tr,ca,te=[x[np.isfinite(x[target])&np.isfinite(x[past])].copy() for x in split(d,m)]
    if min(map(len,(tr,ca,te)))<30:raise ValueError('Insufficient rows')
    if limit and len(tr)>limit:tr=tr.sample(limit,random_state=42)
    y=tr[target].to_numpy(); yc=ca[target].to_numpy(); yt=te[target].to_numpy(); models={}
    def add(name,a,b):models[name]=(np.asarray(a),np.asarray(b))
    def const(x,n):return np.tile(x,(n,1))
    hist=np.quantile(y,Q);add('historical',const(hist,len(ca)),const(hist,len(te)))
    hourly={k:np.quantile(g[target],Q) for k,g in tr.groupby('ny_hour') if len(g)>=30}
    add('session',np.stack([hourly.get(k,hist) for k in ca.ny_hour]),np.stack([hourly.get(k,hist) for k in te.ny_hour]))
    # Multiplicative persistence with a one-point stabilizer, trained only on train.
    ratio=np.quantile((y+1)/(tr[past].to_numpy()+1),Q)
    add('persistence',(ca[past].to_numpy()[:,None]+1)*ratio-1,(te[past].to_numpy()[:,None]+1)*ratio-1)
    small=tr.sample(min(linear_limit,len(tr)),random_state=42)
    a=[];b=[]
    for q in Q:
        model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),QuantileRegressor(quantile=q,alpha=.001,solver='highs'));model.fit(small[P],small[target]);a.append(model.predict(ca[P]));b.append(model.predict(te[P]))
    add('quantile_har',np.array(a).T,np.array(b).T)
    for name,cols in [('hgb_past',P),('hgb_ewma',P+E),('hgb_temporal',P+E+T)]+([('hgb_calendar',P+E+T+C),('hgb_history',P+E+T+C+I)] if proxy else []):
        a=[];b=[]
        for q in Q:
            model=HistGradientBoostingRegressor(loss='quantile',quantile=q,max_iter=100,max_leaf_nodes=15,learning_rate=.08,early_stopping=False,random_state=42);model.fit(tr[cols],y);a.append(model.predict(ca[cols]));b.append(model.predict(te[cols]))
        add(name,np.array(a).T,np.array(b).T)
    add('ensemble', (ordered(models['hgb_past'][0])+ordered(models['quantile_har'][0]))/2,(ordered(models['hgb_past'][1])+ordered(models['quantile_har'][1]))/2)
    rows=[]; intervals=[];daily=[];audit=[]
    for name,(a,b) in models.items():
        crossing=float(np.mean(np.any(np.diff(b,axis=1)<0,axis=1)));a,b=ordered(a),ordered(b);offset=calibrate(yc,a)
        for variant,p in [('raw',b),('calibrated',ordered(b+offset))]:
            for subset,mask,yy in [('balanced',np.ones(len(te),bool),yt),('strict',np.isfinite(te[strict]),te[strict].to_numpy())]:
                mask=np.asarray(mask); z=yy[mask]; pred=p[mask]
                if not len(z):continue
                base=dict(month=m,horizon=h,model=name,variant=variant,subset=subset,n=len(z)); r,i=evaluate(z,pred); rows.extend([{**base,**v} for v in r]);intervals.extend([{**base,**v} for v in i]);
                dates=pd.to_datetime(te.available_ms.to_numpy()[mask],unit='ms',utc=True).strftime('%Y-%m-%d'); loss=pin(z,pred)
                for date in np.unique(dates):
                    ix=dates==date
                    for j,q in enumerate(Q):daily.append({**base,'date':date,'n':int(ix.sum()),'quantile':q,'sum_pinball':float(loss[ix,j].sum())})
        audit.append(dict(month=m,horizon=h,model=name,train=len(tr),cal=len(ca),test=len(te),linear_train=len(small),raw_crossing=crossing,offsets=json.dumps(offset.tolist())))
    return rows,intervals,daily,audit

def main():
    import polars as pl
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--horizons',type=int,nargs='+',choices=H,default=[60]);p.add_argument('--months',nargs='+',choices=MONTHS,default=MONTHS);p.add_argument('--max-train',type=int,default=0);p.add_argument('--linear-limit',type=int,default=5000);p.add_argument('--threads',type=int,default=6);p.add_argument('--calendar-proxy',action='store_true');a=p.parse_args()
    if a.max_train<0 or a.linear_limit<30 or a.threads<1:p.error('Invalid limits')
    cfg=json.loads((a.source/'config.json').read_text()); features=P+E+ (C+I if a.calendar_proxy else [])
    if cfg['version']!='1.2A.4' or not set(P+E)<=set(cfg['market_feature_allowlist']) or (a.calendar_proxy and not set(C+I)<=set(cfg['economic_proxy_allowlist'])):raise ValueError('Incompatible source')
    cols=['available_ms','label_end_ms']+features+[f'{k}_{h}s' for h in set(a.horizons) for k in ('rv','strict_rv')]
    frames=[pd.DataFrame(pl.read_parquet(f,columns=cols).to_dict(as_series=False)) for f in sorted((a.source/'market').glob('????-??-??.parquet')) if '2025-12-01'<=f.stem<'2026-10-01'];d=pd.concat(frames,ignore_index=True);del frames
    if d.available_ms.duplicated().any() or not pd.api.types.is_integer_dtype(d.available_ms) or not pd.api.types.is_integer_dtype(d.label_end_ms) or (d.label_end_ms<d.available_ms+600000).any():raise ValueError('Invalid keys/boundaries')
    d=temporal(d.replace([np.inf,-np.inf],np.nan));a.output.mkdir(parents=True,exist_ok=False);(a.output/'config.json').write_text(json.dumps({**vars(a),'research_only':True,'point_in_time_verified':False,'quantiles':Q.tolist(),'source_config':cfg},default=str,indent=2)); accum=[[],[],[],[]]
    with threadpool_limits(limits=a.threads):
        for h in a.horizons:
            for m in a.months:
                for dest,part,name in zip(accum,fold(d,m,h,a.max_train,a.calendar_proxy,a.linear_limit),['metrics','intervals','daily_errors','folds']):
                    dest.extend(part);pd.DataFrame(dest).to_csv(a.output/(name+'.csv'),index=False)
                print(m,h,'complete',flush=True)
if __name__=='__main__':main()
