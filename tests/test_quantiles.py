import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from train_quantiles import ordered,pin,calibrate,evaluate,Q

def test_order():
    p=ordered(np.array([[7,6,5,4,3,2,-1]]));assert (np.diff(p)>=0).all() and p.min()==0

def test_pin():
    assert np.allclose(pin(np.array([2]),np.ones((1,7))),Q)

def test_calibrate():
    y=np.arange(100.);p=np.zeros((100,7));assert np.allclose(calibrate(y,p),np.quantile(y,Q))

def test_interval():
    r,i=evaluate(np.array([3.]),np.arange(7.)[None,:]);assert i[0]['coverage']==1 and i[0]['interval_score']==6
