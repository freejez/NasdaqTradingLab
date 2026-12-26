import argparse,sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,polars as pl,joblib
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,mean_absolute_error,mean_squared_error
from src.ml.engine import *
def ms(s): return int(pd.Timestamp(s,tz='UTC').timestamp()*1000)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',type=Path,default=ROOT/'data/ml_v1'); p.add_argument('--threads',type=int,default=6); p.add_argument('--folds',type=int,default=7); p.add_argument('--models',default='logistic,hgb_classifier,hgb_regressor,mlp'); p.add_argument('--max-train',type=int,default=300000); a=p.parse_args()
    manifest=json.loads((a.dataset/'manifest.json').read_text()); files=[a.dataset/(r['date']+'.parquet') for r in manifest['partitions']]; cols=list(dict.fromkeys(KEY+FEATURES+COUNTS+['entry_ms','exit_ms','target_pnl','target_profitable']))
    if any(not '2025-12-01'<=f.stem<'2026-10-01' for f in files): raise ValueError('Reserved date')
    frames=[]
    for f in files:
        q=pl.read_parquet(f,columns=cols).with_columns([pl.col(c).cast(pl.Float32) for c in FEATURES+COUNTS if c!='side']); frames.append(pd.DataFrame(q.to_dict(as_series=False)))
    d=pd.concat(frames,ignore_index=True); del frames
    X=matrix(d); dest=ROOT/'reports'/('ml_'+pd.Timestamp.utcnow().strftime('%Y%m%dT%H%M%S%f')); dest.mkdir(parents=True); results=[]
    (dest/'config.json').write_text(json.dumps({**vars(a),'dataset':str(a.dataset),'features':FEATURES+COUNTS,'thresholds':{'classifier':.55,'regressor':2}},indent=2))
    with threadpool_limits(limits=a.threads):
        for month in range(3,3+a.folds):
            if month>9: raise ValueError('Reserved fold')
            start,end=ms(f'2026-{month:02}-01'),ms(f'2026-{month+1:02}-01'); tr,va=split(d,start,end); ti=np.flatnonzero(tr); vi=np.flatnonzero(va)
            if not len(ti) or not len(vi): raise ValueError('Empty fold')
            if a.max_train and len(ti)>a.max_train: ti=np.sort(np.random.default_rng(42).choice(ti,a.max_train,replace=False))
            v=d.iloc[vi].reset_index(drop=True); pred=v[['available_ms','side','entry_ms','exit_ms','target_pnl','target_profitable']].copy()
            for name in a.models.split(','):
                m=models()[name]; reg=name.endswith('regressor'); y='target_pnl' if reg else 'target_profitable'; t=time.perf_counter(); m.fit(X[ti],d[y].to_numpy()[ti]); elapsed=time.perf_counter()-t
                score=m.predict(X[vi]) if reg else m.predict_proba(X[vi])[:,1]; pred[name]=score; threshold=2 if reg else .55; trades=portfolio(v,score,threshold); trades.to_csv(dest/f'trades_{month:02}_{name}.csv',index=False)
                actual=v[y]; quality=dict(mae=mean_absolute_error(actual,score),rmse=mean_squared_error(actual,score)**.5) if reg else dict(auc=roc_auc_score(actual,score) if actual.nunique()>1 else None,pr_auc=average_precision_score(actual,score),brier=brier_score_loss(actual,score))
                row=dict(month=month,model=name,train_n=len(ti),validation_n=len(vi),fit_seconds=elapsed,**quality,**metrics(trades.target_pnl)); results.append(row); print(row,flush=True); joblib.dump(m,dest/f'model_{month:02}_{name}.joblib'); pd.DataFrame(results).to_csv(dest/'summary.csv',index=False)
            base=portfolio(v,np.zeros(len(v)),0); results.append(dict(month=month,model='all_signals_baseline',**metrics(base.target_pnl))); pd.DataFrame(results).to_csv(dest/'summary.csv',index=False); pl.DataFrame(pred.to_dict('list')).write_parquet(dest/f'predictions_{month:02}.parquet')
    print(dest)
if __name__=='__main__': main()
