import numpy as np
import pandas as pd
import pytest
from scripts.calendar_liquidity import shifted,proxy,CAL,FEATURES,d
from scripts.liquidity_events import measure,second_peaks,family
from scripts.liquidity_indicator import load,risk,pl,T


def test_week_preserves_ny_across_dst():
    t=d.stamp("2026-03-06")+1350*36000
    events=pd.DataFrame([dict(cluster_ms=t,importance=3,count=1,codes="example")])
    assert list(shifted(events,"Week1"))==[t+7*86400000-3600000]
    p=proxy(np.array([t-901000,t-900000]),events,"Local")
    assert np.isnan(p[0,CAL.index("next_event_importance")])
    assert p[1,CAL.index("seconds_to_next_event")]==900
    assert not set(CAL)&set(FEATURES)


def test_duration_stability_and_censoring():
    x=np.ones(600)*2
    assert np.isnan(measure(x)["duration"])
    x[300]=3
    x[310]=3.5
    r=measure(x)
    assert r["duration"]==11 and r["wide_seconds"]==2
    x[300:]=4
    assert measure(x)["duration"]==240 and measure(x)["censored"]==1


def test_tick_boundary_and_gap():
    t=np.arange(0,602000,1000)
    s=np.ones(len(t))
    s[301]=2
    p=second_peaks(t,s,301000)
    assert p[299]==1 and p[300]==2
    keep=(t<50000)|(t>61000)
    assert second_peaks(t[keep],s[keep],301000) is None


def test_cluster_priority():
    assert family("initial-jobless-claims|consumer-price-index")=="CPI"
    assert family("cleveland-fed-median-cpi-mm")!="CPI"


def test_reject_out_of_population():
    x=pl.DataFrame({T:[d.stamp("2026-06-02")],"velocity_60":[1.],
        "velocity_5":[.1],"acceleration_5":[0.],"past_rv_60s":[1.],"ewma_rv_60s":[1.]})
    with pytest.raises(ValueError,match="outside quiet"):
        risk({},x)
