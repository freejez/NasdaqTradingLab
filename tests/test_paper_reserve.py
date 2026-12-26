import pytest
from scripts.paper_ledger import Scenario, Limits, Sizing, replay, size_order
from scripts.paper_reserve import attribution

SPEC=dict(volume_min=.1,volume_max=500,volume_step=.1,trade_contract_size=1,currency_profit="USD")
CFG=Scenario(lots=1)
LIMITS=Limits(3,4.5)


@pytest.mark.parametrize("balance,reserve,cap,ask,lots",[
    (10000,0,None,101,.3),(10000,3,None,101,.2),(10000,0,3,103,.3),
    (10000,0,3,103.01,0),(9996,0,None,101,0),(10000,0,None,90000,.3),
    (10000,0,None,1500000,.1)])
def test_budget(balance,reserve,cap,ask,lots):
    bid=100 if ask<1000 else ask-1
    assert size_order(balance,bid,ask,SPEC,CFG,LIMITS,Sizing(reserve,cap))[0]==lots


def test_freeze_and_loss_split():
    ticks=[(0,100,101),(100,100,106),(300,100,106),(400,95,96),(600,90,91)]
    result=replay(ticks,[(100,1)],SPEC,CFG,LIMITS,Sizing(0,3))
    events=result["events"]
    assert events[1]["quote_ms"]==0 and events[2]["lots"]==.3
    trade,=attribution(events,CFG,SPEC,LIMITS)
    assert trade["latency_loss"]==pytest.approx(1.35)
    assert trade["stop_excess_trigger"]==pytest.approx(.54)
    assert trade["daily_excess_trigger"]==0
    assert trade["daily_excess_fill"]==pytest.approx(.09)


def test_stale_and_limits():
    ticks=[(0,100,101),(1001,100,101)]
    assert replay(ticks,[(1001,1)],SPEC,CFG,LIMITS,Sizing(0,3))["events"][-1]["event"]=="stale_reject"
    with pytest.raises(ValueError):
        replay(ticks,[],SPEC,CFG,None,Sizing(0,3))
    with pytest.raises(ValueError):
        replay(ticks,[],SPEC,CFG,LIMITS,Sizing(-1,3))
