import numpy as np
from scripts.early_movement import execution,outcomes,DIR,CONTROLS
from scripts.summarize_early_movement import interval
import polars as pl


def test_latency_and_spread():
    t=np.arange(0,63000,100)
    bid=t/1000+100
    r=execution(t,bid,bid+2,1000)
    assert r["entry_ms"]==1200 and r["exit_quote_ms"]==61200
    assert np.isclose(r["long_net"],57)
    assert np.isclose(r["short_net"],-63)
    assert execution(t,bid,bid+2,3000)=={}
    bad=bid.copy()
    bad[15]=0
    assert execution(t,bad,bid+2,1000)=={}


def test_hit_is_not_fixed_horizon_direction():
    t=np.arange(0,130000,1000)
    bid=np.full(len(t),100.)
    bid[79]=145
    bid[120]=90
    q=pl.DataFrame(dict(time_msc=t,bid=bid,ask=bid+2))
    df,r=outcomes(q,np.array([61000]),np.array([80000]),np.array([70000]),np.array([True]))
    assert df.side.iloc[0]==1 and df.fwd.iloc[0]==-10
    assert df.lead.iloc[0]==19 and df.runlead.iloc[0]==9
    assert r[0]["entry_to_onset"]==45


def test_no_future_inputs():
    for cols in [DIR,*CONTROLS.values()]:
        assert not set(cols)&{"side","y40","fwd","label","lead","signal_to_onset"}


def test_blocks():
    assert np.allclose(interval(np.array([1.,2.]),np.array([2,4]),np.array([[0,1],[1,1]])),.5)

