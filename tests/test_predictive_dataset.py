import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from build_predictive_dataset import day

def test_regular():
 t=np.arange(0,1800000,100,dtype=np.int64);b=100+t/1000;a=b+2
 m,e=day(t,b,a,[700000],'balanced');assert np.isclose(m[0]['rv_60s'],np.sqrt(60));assert m[0]['shock_60s']==0;assert np.isclose(e[0]['net_return_60s'],57);assert np.isclose(e[1]['net_return_60s'],-63)
def test_boundary():
 t=np.arange(0,800000,100);b=np.ones(len(t))*100;m,e=day(t,b,b+2,[700000],'balanced');assert np.isnan(m[0]['rv_600s']);assert np.isnan(e[0]['net_return_600s'])
def test_causal():
 t=np.arange(0,1800000,100);b=np.ones(len(t))*100;c=b.copy();c[t>=700000]+=10
 m,_=day(t,b,b+2,[700000],'balanced');n,_=day(t,c,c+2,[700000],'balanced');assert m[0]['past_rv_60s']==n[0]['past_rv_60s']==0;assert n[0]['market_return_5s']==10
