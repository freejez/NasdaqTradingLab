import numpy as np
import polars as pl
from src.research.regime.engine import features

def ticks(n=1100):
    return pl.DataFrame({'time_msc':np.arange(n)*1000+100,'bid':100+np.arange(n)*0.1,'ask':102+np.arange(n)*0.1})

def test_causal():
    a=features(ticks()); b=features(ticks(1000)); assert a.head(1000).equals(b)

def test_velocity():
    a=features(ticks()); assert abs(a['velocity_60'][-1]-0.1)<1e-9; assert a['velocity_60'][0] is None

def test_gap():
    t=ticks(100).with_columns(pl.when(pl.col('time_msc')>=50000).then(pl.col('time_msc')+100000).otherwise(pl.col('time_msc')).alias('time_msc')); a=features(t); assert a['velocity_60'].null_count()==100
