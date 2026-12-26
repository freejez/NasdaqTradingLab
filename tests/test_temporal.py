import numpy as np
from src.ml.temporal import window_indices,targets

def test_causal():
    t=np.arange(100)*1000; s=np.zeros(100); idx=window_indices(t,s,80000,5,10); assert t[idx[-1]]==80000 and t[idx[0]]==35000

def test_gap():
    t=np.arange(100)*1000; s=(t>=50000).astype(int); assert window_indices(t,s,80000,5,10) is None

def test_targets():
    t=np.arange(700)*1000; b=100+np.arange(700)*.1; a=b+1; r=targets(t,b,a,0,1,10); assert r['entry_ms']==1000 and r['label_end_ms']==601000; assert r['b1_reason']=='tp'; assert r['return_5s']<0

def test_incomplete():
    t=np.arange(100)*1000; assert targets(t,t+100,t+101,0,1,10) is None
