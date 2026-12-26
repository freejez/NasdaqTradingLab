import pytest
from scripts.paper_ledger import Scenario, replay

SPEC=dict(volume_min=.1,volume_max=500,volume_step=.1,trade_contract_size=1,
          currency_profit="USD")


@pytest.mark.parametrize("side,move,reason",[(1,12,"tp"),(-1,-12,"tp"),(1,-8,"sl"),(-1,8,"sl")])
def test_first_touch_and_delayed_exit(side,move,reason):
    ticks=[(0,100,101),(199,200,201),(200,100,101),(300,100+move,101+move),
           (499,100+move,101+move),(500,100,101)]
    result=replay(ticks,[(0,side),(400,-side)],SPEC)
    events=result["events"]
    assert [r["event"] for r in events]==["signal","entry","trigger","busy","exit"]
    assert events[1]["at"]==200 and events[2]["reason"]==reason
    assert events[-1]["points"]==-2 and events[-1]["at"]==500
    assert result["balance_eur"]==pytest.approx(9999.82)
    assert result["max_drawdown_eur"]==pytest.approx(1.08 if reason=="tp" else .90)


def test_timeout_and_costs():
    rows=[(t,100,101) for t in (0,200,1200,1400)]
    trade=replay(rows,[(0,-1)],SPEC,Scenario(horizon_ms=1000))["events"][-1]
    assert trade["reason"]=="timeout" and trade["usd"]==pytest.approx(-.2)
    assert trade["at"]==1400


def test_margin_and_lot_step():
    ticks=[(0,30000,30001),(200,30000,30001)]
    assert replay(ticks,[(0,1)],SPEC,Scenario(starting_eur=20))["events"][-1]["event"]=="margin_reject"
    with pytest.raises(ValueError,match="invalid scenario"):
        replay(ticks,[(0,1)],SPEC,Scenario(lots=.15))


@pytest.mark.parametrize("tail",[(200,101,100),(200,100,float("nan")),(-1,100,101),
                                  (30001,100,101),(200,100,101)])
def test_bad_or_incomplete(tail):
    with pytest.raises(ValueError):
        replay([(0,100,101),tail],[(0,1)],SPEC)

from scripts.paper_ledger import Limits


def test_planned_position_and_spread_budget():
    for ask,cap in [(101,.89),(112,1.)]:
        events=replay([(0,100,101),(200,100,ask)],[(0,1)],SPEC,
                      limits=Limits(cap,2))["events"]
        assert events[-1]["event"]=="position_reject"


def test_daily_limit_latches_on_equity_even_after_rebound():
    ticks=[(0,100,101),(200,100,101),(300,90,91),(500,106,107),(600,106,107)]
    result=replay(ticks,[(0,1),(600,-1)],SPEC,limits=Limits(.9,.9))
    assert result["balance_eur"]>10000
    assert [r["event"] for r in result["events"]]==[
        "signal","entry","daily_limit","trigger","exit","daily_halt"]


def test_daily_remaining_and_overrun():
    first=[(0,100,101),(200,100,101),(300,92,93)]
    decisions=[(0,1),(600,-1)]
    limited=Limits(1,1.5)
    result=replay(first+[(500,92,93),(600,92,93),(800,92,93)],decisions,SPEC,limits=limited)
    assert result["events"][-1]["event"]=="daily_reject"
    result=replay(first+[(500,80,81),(600,80,81)],decisions,SPEC,limits=limited)
    assert result["events"][-1]["event"]=="daily_halt"
    assert result["balance_eur"]<9998.5


def test_limit_scope():
    with pytest.raises(ValueError,match="one UTC day"):
        replay([(86399999,100,101),(86400000,100,101)],[],SPEC,limits=Limits(1,2))
    with pytest.raises(ValueError,match="risk limits"):
        replay([],[],SPEC,limits=Limits(float("nan"),2))


def test_legacy_difference():
    from scripts.paper_stress import compare
    rows=compare(SPEC)
    assert len(rows)==12
    assert sum(r["legacy"]["pnl"]!=r["exit"]["points"] for r in rows)==6
