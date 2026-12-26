import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from research.engine import quality,features,dynamics

def test_quality():
    q,v=quality(np.array([0,0,40000]),np.array([1.,2.,3.]),np.array([2.,1.,4.])); assert q['invalid']==1 and q['same_timestamp']==1 and q['gaps']==1

def test_features():
    t=np.array([0,500,1000]); b=np.array([10.,12.,11.]); f=features(t,b,b+2,1); assert list(f['mid_close'])==[13,12] and list(f['tick_count'])==[2,1]

def test_dynamics():
    r=dynamics(np.array([0,1000,2000,50000]),np.array([0.,2.,4.,100.]),(1,)); assert r[1]['samples']==2 and r[1]['median_abs_velocity']==2
