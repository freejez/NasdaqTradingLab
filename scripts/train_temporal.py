import argparse,sys,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader
from src.ml.neural import *

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path);p.add_argument('--month',default='2026-03');p.add_argument('--model',choices=['static','mlp','cnn','multiscale'],default='multiscale');p.add_argument('--limit',type=int,default=10000);p.add_argument('--epochs',type=int,default=3);p.add_argument('--threads',type=int,default=6);p.add_argument('--batch',type=int,default=256);p.add_argument('--resume',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
 if a.month not in [f'2026-{i:02}' for i in range(3,10)]: p.error('Reserved or unsupported month')
 root=a.source or max((ROOT/'reports').glob('temporal_*'),key=lambda x:x.stat().st_mtime); torch.set_num_threads(a.threads);torch.manual_seed(42)
 import polars as pl
 frames=[]
 for f in sorted(root.glob('????-??-??/targets.parquet')):
  if f.parent.name[:7]>a.month:continue
  frames.append(pl.read_parquet(f).with_columns(pl.lit(f.parent.name).alias('date')))
 rows=pd.DataFrame(pl.concat(frames).to_dict(as_series=False)).sort_values(['available_ms','side']); tr,ca,te=split(rows,a.month)
 if a.limit: tr=tr.sample(min(a.limit,len(tr)),random_state=42).sort_values('available_ms');ca=ca.sample(min(a.limit,len(ca)),random_state=42).sort_values('available_ms');te=te.sample(min(a.limit,len(te)),random_state=42).sort_values('available_ms')
 if min(map(len,(tr,ca,te)))==0:raise ValueError('Empty split')
 # fit channel statistics on training days only, before calibration boundary
 samples=[]
 for day in tr.date.unique():
  x=np.load(root/day/'channels.npy',mmap_mode='r'); t=np.load(root/day/'times.npy',mmap_mode='r'); samples.append(x[t<=tr[tr.date==day].available_ms.max()][::30])
 x=np.concatenate(samples);mean=np.nan_to_num(np.nanmean(x,0));scale=np.maximum(np.nan_to_num(np.nanstd(x,0)),1e-6);center=torch.tensor(tr[REG].mean().to_numpy(),dtype=torch.float32);ys=torch.tensor(np.maximum(tr[REG].std().to_numpy(),1e-6),dtype=torch.float32)
 loaders=[DataLoader(Store(root,r,mean,scale),batch_size=a.batch,shuffle=False,num_workers=0) for r in (tr,ca,te)]
 model=Model(a.model);opt=torch.optim.AdamW(model.parameters(),lr=.001);out=a.output or ROOT/'reports'/f'neural_{a.month}_{a.model}_{a.limit}';out.mkdir(parents=True,exist_ok=True)
 cfg={'source':str(root.resolve()),'month':a.month,'model':a.model,'limit':a.limit,'batch':a.batch};best=float('inf');bad=0;first=0;hist=[]
 if a.resume:
  ck=torch.load(out/'last.pt',weights_only=False);assert ck['config']==cfg;model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);first=ck['epoch']+1;best=ck['best'];bad=ck['bad'];hist=ck['history']
 def evaluate(loader):
  model.eval();pred=[];total=0;n=0
  with torch.no_grad():
   for *inp,y,c in loader:
    z=model(*inp);total+=loss(z,y,c,center,ys).item()*len(y);n+=len(y);pred.append(z.numpy())
  return total/n,np.concatenate(pred)
 for epoch in range(first,a.epochs):
  start=time.perf_counter();model.train();total=0
  for *inp,y,c in loaders[0]:
   opt.zero_grad();l=loss(model(*inp),y,c,center,ys);l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();total+=l.item()*len(y)
  val,_=evaluate(loaders[1]);hist.append({'epoch':epoch,'train':total/len(tr),'calibration':val,'seconds':time.perf_counter()-start});print(hist[-1],flush=True)
  if val<best:best=val;bad=0;torch.save(model.state_dict(),out/'best.pt')
  else:bad+=1
  torch.save({'config':cfg,'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'best':best,'bad':bad,'history':hist},out/'last.pt');pd.DataFrame(hist).to_csv(out/'epochs.csv',index=False)
  if bad>=3:break
 model.load_state_dict(torch.load(out/'best.pt',weights_only=True));_,cp=evaluate(loaders[1]);_,tp=evaluate(loaders[2]);cp=cp[:,:15]*ys.numpy()+center.numpy();tp=tp[:,:15]*ys.numpy()+center.numpy()
 choices=[]
 for threshold in (0,2,5,10):
  t=portfolio(ca,cp[:,9:],threshold);choices.append((sum(v[4] for v in t),threshold,len(t)))
 eligible=[v for v in choices if v[0]>0 and v[2]>=50];threshold=max(eligible)[1] if eligible else None;t=portfolio(te,tp[:,9:],threshold) if threshold is not None else []
 pd.DataFrame(t,columns=['available_ms','side','barrier','score','pnl','exit_ms']).to_csv(out/'trades.csv',index=False)
 pd.DataFrame({'target':REG,'mae':np.abs(tp-te[REG].to_numpy()).mean(0),'rmse':np.sqrt(((tp-te[REG].to_numpy())**2).mean(0))}).to_csv(out/'metrics.csv',index=False)
 (out/'summary.json').write_text(json.dumps({**cfg,'counts':[len(tr),len(ca),len(te)],'threshold':threshold,'trades':len(t),'pnl':sum(v[4] for v in t),'calibration':choices,'sampled':bool(a.limit)},indent=2));np.savez(out/'normalization.npz',mean=mean,scale=scale,center=center.numpy(),target_scale=ys.numpy())
 model.eval();inputs=tuple(torch.zeros(1,24,n) for _,n in SCALES)+(torch.zeros(1,2),);torch.onnx.export(model,inputs,str(out/'model.onnx'),input_names=['s1','s5','s30','m1','static'],output_names=['prediction'],opset_version=17,dynamo=False);print(out)
if __name__=='__main__':main()
