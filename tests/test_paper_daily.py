import pytest
from scripts.paper_daily import jump, paired, ledger, summarize

SPEC=dict(volume_min=.1,volume_max=500,volume_step=.1,trade_contract_size=1,currency_profit="USD")


def test_jump_boundaries():
    ticks=[(i,100,102) for i in range(-1000,5000,1000)]
    assert jump(ticks+[(5000,150,151)],0)==0
    assert jump(ticks[1:],0) is None
    assert jump(ticks[:-1],0) is None
    assert jump(ticks[:2]+ticks[3:],0) is None
    assert jump(ticks[:1]+[(0,104,106)]+ticks[1:],0)==4
    with pytest.raises(ValueError):
        jump([(-1,103,101)],0)


def test_paired():
    assert paired([])==dict(n=0)
    assert paired([3])["ci95"] is None
    assert paired([1,1])["ci95"]==[1,1]
    assert paired([-4,0,2])==paired([-4,0,2])


def test_exposure_and_missing_pair():
    ticks=[(0,100,101),(300,100,101),(500,90,91),(700,89,90)]
    arms=ledger(ticks,100,SPEC)
    assert arms["fixed"]["lots"]==arms["reserve"]["lots"]==.2
    assert arms["base"]["lots"]==.3
    row=dict(arms=arms,regime="LOW",announced=True,near_control=False,jump=5,control=None)
    summary=summarize([row])
    assert summary["jump_points"]["True"]["delta"]["n"]==0
    assert summary["equal_lots"]["mean"]==0
    assert summary["arms"]["base"]["worst"]==pytest.approx(3.51)


def test_stale_is_zero_not_matched():
    arms=ledger([(0,100,101),(1100,100,101)],1100,SPEC)
    result=summarize([dict(arms=arms,regime="UNKNOWN",announced=False,
                           near_control=False,jump=4,control=1)])
    assert result["equal_lots"]["n"]==0
    assert result["reserve_minus_base"]["mean"]==0
    assert result["jump_points"]["False"]["delta"]["mean"]==3
