import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from src.ml.neural import REG
TASKS={'all':list(range(15)),'direction':list(range(6)),'excursion':[6,7],'volatility':[8],'pnl':list(range(9,15)),'barrier':[]}
def split4(rows,month):
    test=pd.Timestamp(month+'-01',tz='UTC'); cal=test-pd.offsets.MonthBegin(1); stop=cal+(test-cal)/2; end=test+pd.offsets.MonthBegin(1)
    a,b,c,d=[int(x.timestamp()*1000) for x in (cal,stop,test,end)]
    return (rows[rows.label_end_ms<a],rows[(rows.available_ms>=a)&(rows.label_end_ms<b)],rows[(rows.available_ms>=b)&(rows.label_end_ms<c)],rows[(rows.available_ms>=c)&(rows.label_end_ms<d)])
def task_loss(z,y,c,center,scale,task,reg_weight=1.,barrier_weight=1.):
    idx=TASKS[task]; terms=[]
    if idx: terms.append(reg_weight*torch.nn.functional.smooth_l1_loss(z[:,idx],((y-center)/scale)[:,idx]))
    if task in ('all','barrier'): terms.append(barrier_weight*torch.nn.functional.cross_entropy(z[:,15:].reshape(-1,3),c.reshape(-1)))
    return sum(terms)
def metrics(y,p,mean,idx):
    out=[]
    for i in idx:
        a,b=y[:,i],p[:,i]; e=b-a; mse=np.mean(e**2); denom=np.mean((a-a.mean())**2); base=np.mean(abs(a-mean[i])); zero=np.mean(abs(a))
        corr=np.std(a)>0 and np.std(b)>0
        out.append(dict(target=REG[i],mae=np.mean(abs(e)),rmse=np.sqrt(mse),r2=1-mse/denom if denom else np.nan,mean_baseline_mae=base,skill_mean=1-np.mean(abs(e))/base if base else np.nan,zero_baseline_mae=zero,skill_zero=1-np.mean(abs(e))/zero if zero else np.nan,pearson=np.corrcoef(a,b)[0,1] if corr else np.nan,spearman=spearmanr(a,b).statistic if corr else np.nan,directional_accuracy=np.mean(np.sign(a)==np.sign(b)) if i<6 else np.nan,pred_mean=b.mean(),pred_std=b.std()))
    return pd.DataFrame(out)
def barrier_metrics(logits,actual):
    prob=torch.softmax(torch.tensor(logits).reshape(-1,6,3),dim=-1).numpy(); rows=[]
    for j in range(6):
        for k in range(3):
            p=prob[:,j,k]; y=actual[:,j]==k
            for lo in np.arange(0,1,.1):
                mask=(p>=lo)&(p<lo+.1 if lo<.89 else p<=1)
                if mask.any(): rows.append(dict(barrier=j+1,reason=k,lower=lo,n=mask.sum(),predicted=p[mask].mean(),observed=y[mask].mean(),brier=np.mean((p[mask]-y[mask])**2)))
    return pd.DataFrame(rows)
