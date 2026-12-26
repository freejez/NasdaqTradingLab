import pandas as pd,numpy as np
from src.ml.engine import *
def test_aggregation():
    d=pd.read_csv('/tmp/sample.csv') if False else pd.DataFrame([{**dict.fromkeys(RAW,0), 'available_ms':100,'entry_ms':200,'exit_ms':300,'side':1,'family':'fixed','mode':'reversal','target_pnl':1,'target_profitable':1}]*2)
    a=aggregate(d); assert len(a)==1 and a.signal_count.iloc[0]==2; assert matrix(a).shape[1]==len(FEATURES+COUNTS)
    d.loc[1,'target_pnl']=2
    import pytest
    with pytest.raises(ValueError): aggregate(d)
def test_split():
    d=pd.DataFrame(dict(available_ms=[0,900000,1000000],entry_ms=[1,900001,1000001],exit_ms=[2,900002,1000002])); tr,va=split(d,1000000,2000000); assert tr.tolist()==[True,False,False]; assert va.tolist()==[False,False,True]
def test_portfolio():
    d=pd.DataFrame(dict(available_ms=[1,1,2,11],side=[1,-1,1,1],entry_ms=[2,2,3,12],exit_ms=[10,10,5,13],target_pnl=[1,-2,3,4])); assert portfolio(d,[.8,.9,.9,.9],.5).target_pnl.tolist()==[-2,4]
def test_registry(): assert not any(c.startswith('target_') or c.endswith('_ms') for c in FEATURES+COUNTS)
