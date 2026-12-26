import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_data_quality import *
def test_regular():
    t=np.arange(100)*1000;b=np.arange(100)+100.;z,r=grid_quality(t,b,b+2,10000,60);assert r=='ok' and accepted(z[0],2000,1) and np.isclose(z[2],np.sqrt(60))
def test_stale():
    assert not accepted(np.array([0,3000,0]),2000,1);assert accepted(np.array([0,3000,0]),5000,1)
def test_gap():
    t=np.array([0,1000,40000]);b=np.ones(3);assert grid_quality(t,b,b,0,40)[1]=='gap'
def test_dense():
    t=np.arange(150)*1000;b=np.ones(150)*100;b[80:]+=80;rt,f,s=dense_shocks(t,b,b+2);assert shock_label(rt,f,s,75000,10)==1;assert shock_label(rt,f,s,85000,10)==0;assert np.isnan(shock_label(rt,f,s,0,5))
def test_missing():
    assert np.isnan(shock_label(np.array([1000,3000]),np.array([False,False]),np.array([0,0]),0,3))
