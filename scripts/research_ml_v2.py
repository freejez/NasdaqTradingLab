import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,polars as pl,joblib
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import roc_auc_score,mean_absolute_error
from threadpoolctl import threadpool_limits
from src.ml.engine import FEATURES,COUNTS,matrix,models,portfolio,metrics,split
from src.ml.research_v2 import routes,bins,boundary,choose_threshold

def ms(s): return int(pd.Timestamp(s,tz='UTC').timestamp()*1000)
def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,default=ROOT/'data/ml_v1');p.add_argument('--v1-report',type=Path);p.add_argument('--threads',type=int,default=6);p.add_argument('--folds',type=int,default=7,choices=range(1,8));p.add_argument('--max-train',type=int,default=200000);p.add_argument('--importance-sample',type=int,default=3000);p.add_argument('--diagnostics-only',action='store_true');a=p.parse_args()
 source=a.v1_report or max((r for r in (ROOT/'reports').glob('ml_*') if (r/'predictions_03.parquet').exists()),key=lambda r:r.stat().st_mtime)
 dest=ROOT/'reports'/('mlresearch_v2_'+pd.Timestamp.utcnow().strftime('%Y%m%dT%H%M%S%f'));dest.mkdir(parents=True)
 (dest/'config.json').write_text(json.dumps({**vars(a),'dataset':str(a.dataset),'v1_report':str(source),'features':FEATURES+COUNTS},default=str,indent=2))
 calibration=[]; importance=[]; results=[]; correlations=[]; mi=[]
 for month in range(3,3+a.folds):
  q=pd.DataFrame(pl.read_parquet(source/f'predictions_{month:02}.parquet').to_dict(as_series=False))
  for name in ['logistic','hgb_classifier','hgb_regressor','mlp']:
   if name in q: calibration.append(bins(q,q[name].to_numpy(),name.endswith('regressor')).assign(month=month,model=name))
 pd.concat(calibration).to_csv(dest/'v1_calibration.csv',index=False)
 if a.diagnostics_only: print(dest);return
 manifest=json.loads((a.dataset/'manifest.json').read_text());cols=list(dict.fromkeys(FEATURES+COUNTS+['available_ms','entry_ms','exit_ms','target_pnl','target_profitable']))
 frames=[]
 for r in manifest['partitions']:
  day=r['date'];
  if not '2025-12-01'<=day<'2026-10-01': raise ValueError('Reserved date')
  q=pl.read_parquet(a.dataset/(day+'.parquet'),columns=cols).with_columns([pl.col(c).cast(pl.Float32) for c in FEATURES+COUNTS if c!='side']);frames.append(pd.DataFrame(q.to_dict(as_series=False)).astype({c:'float32' for c in FEATURES+COUNTS if c!='side'}))
 d=pd.concat(frames,ignore_index=True);del frames;X=matrix(d);y=d.target_pnl.to_numpy();rng=np.random.default_rng(42);names=FEATURES+COUNTS
 def sample(idx,n): return np.sort(rng.choice(idx,n,replace=False)) if n and len(idx)>n else idx
 with threadpool_limits(limits=a.threads):
  for month in range(3,3+a.folds):
   start,end=ms(f'2026-{month:02}-01'),ms(f'2026-{month+1:02}-01');inner=ms(f'2026-{month-1:02}-01');tr,va=split(d,start,end);fit,_=split(d,inner,start);cal=boundary(d,inner,start);vi=np.flatnonzero(va);si=sample(vi,a.importance_sample);ti=sample(np.flatnonzero(tr),a.importance_sample)
   if len(si)<2 or len(ti)<2: raise ValueError('Empty fold')
   for name in ['logistic','hgb_classifier','hgb_regressor','mlp']:
    path=source/f'model_{month:02}_{name}.joblib'
    if not path.exists(): continue
    m=joblib.load(path);reg=name.endswith('regressor');target=y if reg else d.target_profitable.to_numpy()
    if not reg and len(np.unique(target[si]))<2: continue
    imp=permutation_importance(m,X[si],target[si],scoring='neg_mean_absolute_error' if reg else 'roc_auc',n_repeats=2,random_state=42,n_jobs=1)
    importance.extend(dict(month=month,model=name,feature=f,importance=float(v),std=float(s)) for f,v,s in zip(names,imp.importances_mean,imp.importances_std))
   for f,v in zip(names,mutual_info_regression(np.nan_to_num(X[ti],nan=0),y[ti],random_state=42)): mi.append(dict(month=month,feature=f,mi=float(v)))
   for f,v in d.iloc[si][names].corrwith(d.iloc[si].target_pnl).items(): correlations.append(dict(month=month,feature=f,correlation=v))
   for route,mask in routes(d).items():
    fi=sample(np.flatnonzero(fit&mask),a.max_train);ci=np.flatnonzero(cal&mask);vv=np.flatnonzero(va&mask)
    if min(len(fi),len(ci),len(vv))<100: continue
    for name in ['logistic','hgb_regressor']:
     reg=name.endswith('regressor');target=y if reg else d.target_profitable.to_numpy()
     if not reg and len(np.unique(target[fi]))<2: continue
     m=models()[name];t=time.perf_counter();m.fit(X[fi],target[fi]);elapsed=time.perf_counter()-t
     predict=lambda idx:m.predict(X[idx]) if reg else m.predict_proba(X[idx])[:,1]
     threshold=choose_threshold(d.iloc[ci],predict(ci),reg,portfolio);score=predict(vv);v=d.iloc[vv];trades=portfolio(v,score,threshold);base=portfolio(v,np.zeros(len(v)),0)
     quality=mean_absolute_error(target[vv],score) if reg else roc_auc_score(target[vv],score) if len(np.unique(target[vv]))>1 else None
     results.append(dict(month=month,route=route,model=name,threshold=threshold,train_n=len(fi),calibration_n=len(ci),validation_n=len(vv),fit_seconds=elapsed,quality=quality,**metrics(trades.target_pnl),baseline_pnl=base.target_pnl.sum(),baseline_n=len(base)))
     trades.to_csv(dest/f'trades_{month:02}_{route}_{name}.csv',index=False);joblib.dump(m,dest/f'model_{month:02}_{route}_{name}.joblib')
     calibration.append(bins(v,score,reg).assign(month=month,model=name,route=route));print(results[-1],flush=True)
   for filename,rows in [('specialized_summary',results),('permutation_importance',importance),('mutual_information',mi),('feature_correlation',correlations)]: pd.DataFrame(rows).to_csv(dest/(filename+'.csv'),index=False)
   pd.concat(calibration,ignore_index=True).to_csv(dest/'score_calibration.csv',index=False)
 print(dest)
if __name__=='__main__':main()
