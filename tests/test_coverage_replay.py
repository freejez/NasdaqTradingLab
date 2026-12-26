import pytest
from scripts.coverage_replay import atr_at,gate,np,pl


def series(times):
    return pl.DataFrame({"time":times,"high":[3.]*len(times),"low":[1.]*len(times),"close":[2.]*len(times)})


def test_closed_bar_and_tolerance():
    a=atr_at(series(list(range(0,900,60))),np.array([839999,840000,900000,1020000,1020001]),True)
    np.testing.assert_allclose(a,[np.nan,np.nan,2,2,np.nan],equal_nan=True)


def test_gap_requires_previous_close():
    f=series([0]+list(range(120,960,60)))
    assert atr_at(f,np.array([960000]),False)[0]==2
    assert np.isnan(atr_at(f,np.array([960000]),True)[0])


def test_reject_out_of_order():
    with pytest.raises(ValueError):
        atr_at(series([60,0]),np.array([120000]),True)


def test_funnel():
    times=np.arange(1000,70001,1000)
    ticks=np.arange(0,670001,100)
    prices=np.ones(len(ticks))*100
    audit,keep=gate([(999,1),(1000,1),(2000,1),(60000,1),(70000,-1)],
        [1,np.nan,1,1,1],times,np.zeros(len(times)),(ticks,prices,prices+1))
    assert keep==[(60000,1)]
    assert audit["rejected"]==dict(no_regime=1,atr=1,past=1,future=1)
