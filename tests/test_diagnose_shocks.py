import pytest
import numpy as np
from scripts.diagnose_shocks import firsts, latest, run_start, category, ratios


def test_segments_and_direction():
    t=np.array([0,60000,120000,121000,182000])
    seg=np.array([0,0,0,1,1])
    direction=np.array([1,1,-1,-1,-1])
    assert firsts(t,seg,direction,60).tolist()==[True,False,False,True,True]
    assert firsts(t,seg,direction,60,True).tolist()==[True,False,True,True,True]


def test_half_open_match():
    assert latest(np.array([1000]),np.array([1000,61000,61001])).tolist()==[-1,1000,-1]
    assert latest(np.array([]),np.array([1000])).tolist()==[-1]


def test_run_and_censoring():
    x=np.array([30,75,0,-25,-76,-80])
    seg=np.array([0,0,0,0,0,1])
    assert run_start(1,x,seg) is None
    assert run_start(4,x,seg)==3
    assert run_start(5,x,seg) is None


def test_active_and_near():
    assert category(False,-75,100)=="already_active"
    assert category(False,40,60)=="near_60_75"
    assert category(True,90,90)=="hit"
    with pytest.raises(ValueError):
        category(False,0,75)


def test_empty_blocks():
    assert np.allclose(ratios(np.array([0,1]),np.array([0,2]),np.array([[0,0],[1,1]])),.5)
