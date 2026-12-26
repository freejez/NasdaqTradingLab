import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from collections import OrderedDict
from pathlib import Path
SCALES=((1,60),(5,60),(30,60),(60,120))
REG=[f'return_{h}s' for h in (5,15,30,60,300,600)]+['mfe','mae','future_rv']+[f'b{i}_pnl' for i in range(1,7)]
REASONS=[f'b{i}_reason' for i in range(1,7)]

def windows(t,s,x,signal):
    out=[]
    for step,n in SCALES:
        ends=signal-np.arange(n-1,-1,-1)*step*1000
        idx=np.searchsorted(t,ends,side='right')-1
        anchor=np.searchsorted(t,signal,side='right')-1
        j=np.maximum(idx,0)
        valid=(idx>=0)&(anchor>=0)&(ends-t[j]<=2000)&(s[j]==s[max(anchor,0)])
        a=x[j].copy(); mask=np.isfinite(a)&valid[:,None]
        out.append(np.concatenate([np.where(mask,a,0),mask.astype(np.float32)],axis=1).T.astype(np.float32))
    return out

class Store(Dataset):
    def __init__(self,root,rows,mean,scale):
        self.root=Path(root); self.rows=rows.reset_index(drop=True); self.mean=mean; self.scale=scale; self.cache=OrderedDict()
        self.days=self.rows.date.to_numpy(); self.signals=self.rows.available_ms.to_numpy(); self.static=self.rows[['side','atr_60']].to_numpy(np.float32); self.y=self.rows[REG].to_numpy(np.float32); self.c=self.rows[REASONS].replace({'tp':0,'sl':1,'timeout':2}).to_numpy(np.int64)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        day=self.days[i]
        if day not in self.cache:
            self.cache[day]=tuple(np.load(self.root/day/(k+'.npy'),mmap_mode='r') for k in ('times','segments','channels'))
            if len(self.cache)>8: self.cache.popitem(last=False)
        self.cache.move_to_end(day)
        w=windows(*self.cache[day],self.signals[i])
        for a in w: a[:12]=np.clip((a[:12]-self.mean[:,None])/self.scale[:,None],-20,20)*a[12:]
        st=self.static[i].copy(); st[1]=np.log1p(st[1]); return (*w,st,self.y[i].copy(),self.c[i].copy())

class Model(nn.Module):
    def __init__(self,kind):
        super().__init__(); self.kind=kind
        self.branches=nn.ModuleList([nn.Sequential(nn.Conv1d(24,16,5,padding=2),nn.ReLU(),nn.Conv1d(16,24,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten()) for _ in range(4)]) if kind in ('cnn','multiscale') else nn.ModuleList()
        dim={'static':26,'mlp':7202,'cnn':26,'multiscale':98}[kind]
        self.head=nn.Sequential(nn.Linear(dim,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,33))
    def forward(self,a,b,c,d,st):
        if self.kind=='static': z=[a[:,:,-1]]
        elif self.kind=='mlp': z=[v.flatten(1) for v in (a,b,c,d)]
        elif self.kind=='cnn': z=[self.branches[0](a)]
        else: z=[m(v) for m,v in zip(self.branches,(a,b,c,d))]
        return self.head(torch.cat(z+[st],1))

def loss(pred,y,c,center,scale):
    return nn.functional.smooth_l1_loss(pred[:,:15],(y-center)/scale)+nn.functional.cross_entropy(pred[:,15:].reshape(-1,3),c.reshape(-1))

def split(rows,month):
    import pandas as pd
    start=pd.Timestamp(month+'-01',tz='UTC'); end=start+pd.offsets.MonthBegin(1); cal=start-pd.offsets.MonthBegin(1)
    a,b,c=[int(v.timestamp()*1000) for v in (cal,start,end)]
    return rows[rows.label_end_ms<a],rows[(rows.available_ms>=a)&(rows.label_end_ms<b)],rows[(rows.available_ms>=b)&(rows.label_end_ms<c)]

def portfolio(rows,pred,threshold):
    choice=pred.argmax(1); score=pred.max(1); order=np.lexsort((-score,rows.available_ms.to_numpy())); end=-1; trades=[]
    for i in order:
        r=rows.iloc[i]; j=int(choice[i])+1
        if score[i]<threshold or r.available_ms<end: continue
        end=int(r[f'b{j}_exit_ms']); trades.append((int(r.available_ms),int(r.side),j,float(score[i]),float(r[f'b{j}_pnl']),end))
    return trades
