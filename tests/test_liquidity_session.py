import numpy as np
import pytest
import scripts.session_monitor as m
from scripts.liquidity_session import backlog


def test_ordered_stall_and_recovery():
    lag=backlog(np.full(6,10.),np.array([0,3000,0,0,0,0]))
    assert lag.tolist()==[10,3010,2020,1030,40,10]
    n,t=m.queue_depth(lag,np.arange(1,7))
    assert n.tolist()==[0,0,1,2,3,0]
    assert t.tolist()==[0,0,2,5,9,0]


def test_empty_and_exact_deadline():
    lag=backlog([1000,0,1],[0,0,0])
    count,ticks=m.queue_depth(lag,[5,0,4])
    assert not count.any() and not ticks.any()


def test_invalid_completion_order():
    with pytest.raises(ValueError):
        m.queue_depth(np.array([3000,1]),[1,1])


def test_event_context_boundaries():
    cuts=np.array([99999,100000,1000000,1900000,1900001])
    assert m.near_event(cuts,np.array([1000000])).tolist()==[False,True,True,True,False]
    assert not m.near_event(cuts,np.array([])).any()


def test_holiday_not_cfd_proof(tmp_path,monkeypatch):
    day="2026-09-07"
    start=m.d.stamp(day)
    file=tmp_path/"test.parquet"
    m.pl.DataFrame({"time_msc":[start,start+30000,start+60001]}).write_parquet(file)
    monkeypatch.setattr(m.diag.build,"path_for",lambda day:file)
    rows=m.silences({day:m.v.sha(file)})
    assert rows.cash_holiday.all() and rows.day_end.tolist()==[False,True]
    assert set(rows.cfd_status)=={"unconfirmed"}
    with pytest.raises(ValueError):
        m.silences({"2026-10-01":"x"})


def test_reorder_exact_limit_duplicate_and_conflict():
    from scripts.session_delivery import Ordered
    q=Ordered(0)
    assert q.push(2000,2000,[2])==[]
    assert q.push(2000,2000,[2])==[]
    with pytest.raises(ValueError):
        q.push(2000,2000,[3])
    assert q.push(3000,3000,[])==[]
    assert q.push(4000,1000,[1])==[(1000,[1]),(2000,[2]),(3000,[])]
    assert q.peak==2 and q.next==4000
    with pytest.raises(ValueError):
        q.push(4000,3000,[])


def test_missing_packet_deadline():
    from scripts.session_delivery import Ordered
    q=Ordered(0)
    with pytest.raises(TimeoutError):
        q.push(4001,4000,[])
    assert q.next==1000
