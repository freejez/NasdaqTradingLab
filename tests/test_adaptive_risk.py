import numpy as np
import pandas as pd
import pytest
from scripts.adaptive_risk import K,quota,calibrate,GROUPS,TARGETS,prev
from scripts.summarize_adaptive_risk import ci


def test_online_budget_and_prefix_invariance():
    rng=np.random.default_rng(42)
    scores=rng.random(K*5+4)
    reference=rng.random(200)
    pos=np.arange(len(scores))%K
    veto=quota(scores,reference,pos)
    assert (veto[:K*5].reshape(-1,K).sum(axis=1)==1).all()
    for cut in (1,9,20,27,83,101):
        assert np.array_equal(quota(scores[:cut],reference,pos[:cut]),veto[:cut])


def test_reset_force_and_first():
    s=np.r_[np.zeros(K),np.ones(K),np.zeros(4),np.ones(2)]
    pos=np.r_[np.arange(K),np.arange(K),np.arange(4),np.arange(2)]
    assert np.flatnonzero(quota(s,np.array([.5]),pos)).tolist()==[K-1,K,2*K+4]
    with pytest.raises(ValueError):
        quota(np.array([np.nan]),np.array([.1]),np.array([0]))


def test_allowlist_and_proxy_boundary():
    for k,cols in GROUPS.items():
        assert not set(cols)&set(TARGETS+["end60","net","mae","widen","L60","S60"])
        assert bool(set(cols)&set(prev.b.CAL))==(k=="CalendarProxy")


def test_platt_prefix_and_sparse_class():
    score=np.linspace(.01,.99,80)
    y=np.arange(60)%2
    a,method=calibrate(score,y)
    assert method=="platt" and np.isfinite(a).all()
    assert np.allclose(a[:60],calibrate(score[:60],y)[0])
    assert calibrate(score,np.zeros(60))[1]=="raw"


def test_identical_paired_outcomes():
    assert np.allclose(ci(np.zeros(3),np.ones(3),np.eye(3)),0)

