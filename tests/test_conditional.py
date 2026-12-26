import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from research.conditional import outcomes,signals,METRICS

def test_buy_spread_and_first_hit():
    t=np.arange(1000)*1000;b=np.full(1000,100.);b[2]=106;b[3:]=90
    v=outcomes(t,b,b+2,0,1,0,0,0)
    assert v[0,0,0,METRICS.index('tp')]==1
    assert v[0,0,0,METRICS.index('sum_pnl')]==4

def test_flat_spread():
    t=np.arange(1000)*1000;b=np.full(1000,100.)
    for side in [-1,1]:
        v=outcomes(t,b,b+2,0,side,0,.25,.5)
        assert v[0,0,0,METRICS.index('sum_pnl')]==-3

def test_crossing():
    assert list(signals(np.arange(5)*1000,np.array([0,0,5,10,10]),1,4,1,0))==[2]

def test_incomplete():
    t=np.arange(10)*1000;b=np.ones(10)
    assert outcomes(t,b,b+1,0,1,0,0,0) is None
