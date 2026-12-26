import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from research.validation import trade,bootstrap

def test_trade():
 t=np.arange(1000)*1000;b=np.ones(1000)*100;a=b+2;b[2:]+=10;a[2:]+=10
 c=dict(direction=1,mode='continuation',horizon=10,tp_points=5,sl_points=5)
 r=trade(t,b,a,0,c);assert r['reason']=='tp' and r['pnl']==7

def test_bootstrap():
 assert np.all(bootstrap([2]*10,np.random.default_rng(42))==20)
