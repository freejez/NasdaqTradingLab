import numpy as np
import pandas as pd
import pytest
from datetime import datetime,timezone
from scripts.build_first_onsets import labels,calendar,d
from scripts.train_first_onsets import conditional,GROUPS
from scripts.summarize_first_onsets import matched
from scripts.archive_macro_sources import archive


def test_onset_clusters_and_risk():
    grid=np.arange(360)*1000
    delta=np.zeros(360)
    delta[[100,160,221]]=80
    risk,y,ev,starts=labels(grid,grid,np.zeros(360),delta,75,np.roll(delta,1))
    assert ev.tolist()==[100000,221000]
    assert not risk[59] and risk[60] and not risk[101] and risk[220]
    assert y[99]==1 and y[100]==0 and y[220]==1 and np.isnan(y[-1])
    assert starts==ev.tolist()


def test_calibration_only():
    p=np.array([.01,.02,.1,.4])
    cal=np.array([1,1,0,0],bool)
    groups=np.array([1,1,1,2])
    a=conditional(p,np.array([0,1,0,1]),cal,groups)
    b=conditional(p,np.array([0,1,1,0]),cal,groups)
    assert np.array_equal(a,b) and a[-1]==.4


def test_proxy_isolation():
    rows=calendar()
    assert len(rows)==844 and max(rows)<d.stamp("2026-10-01")
    assert set(GROUPS["Technical"]).isdisjoint(d.C)
    assert set(d.C)<=set(GROUPS["CalendarProxy"])


def test_same_budget():
    frame=pd.DataFrame(dict(model=["A","B"],month=[3,3],subset=["all"]*2,level=[75]*2,
        alerts=[100,50],caught=[30,20],eligible=[40,40],total=[45,45],before25=[4,5],
        censored=[0,0],unknown=[0,0]))
    x=matched(frame)
    assert x.expected.tolist()==[15,20] and x.budget.tolist()==[50,50]


def test_archive_immutable(tmp_path):
    now=datetime.now(timezone.utc)
    a=archive("bls",b"BEGIN:VCALENDAR\nEND:VCALENDAR",now,tmp_path)
    b=archive("bls",b"BEGIN:VCALENDAR\nEND:VCALENDAR",now,tmp_path)
    assert a!=b and (a/"metadata.json").is_file()
    assert (archive("fed",b"<rss></rss>",now,tmp_path)/"monetary.xml").exists()
    with pytest.raises(ValueError):
        archive("fed",b"<html>Error</html>",now,tmp_path)
