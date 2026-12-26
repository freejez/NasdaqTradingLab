import numpy as np
import pandas as pd
from src.research.adaptive import bar_features,label,segments,enrich

def test_bar_availability():
    b=pd.DataFrame(dict(time=np.arange(220)*900,close=np.arange(220)+100,high=np.arange(220)+101,low=np.arange(220)+99))
    f=bar_features(b,900)
    assert f.available_ms.iloc[0]==900000
    assert pd.notna(f.ema_900_200.iloc[199])
    assert pd.isna(f.ema_900_200.iloc[198])

def test_label():
    t=np.arange(1000)*1000; b=np.arange(1000,dtype=float)+100; a=b+2
    r=label(t,b,a,0,1,tp=5,sl=50)
    assert r['entry_ms']==1000 and r['target_reason']=='tp' and r['target_pnl']>=5

def test_gap():
    assert segments(np.array([0,1000,50000]),np.ones(3),np.ones(3))==[(0,2),(2,3)]

def test_er():
    f=pd.DataFrame(dict(second=np.arange(1000),available_ms=(np.arange(1000)+1)*1000,mid=np.arange(1000)+100,segment=0))
    r=enrich(f,{})
    assert r.er_5_300.iloc[-1]==1 and pd.isna(r.er_5_300.iloc[299])
