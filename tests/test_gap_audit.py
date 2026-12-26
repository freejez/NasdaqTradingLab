from datetime import datetime, timezone
import pytest
from scripts.gap_audit import inspect_window, check, family, anchors, delta
from scripts.paper_daily import jump


def test_dst_and_families():
    dates=[datetime.fromtimestamp(x["ms"]/1000,timezone.utc) for x in anchors()]
    assert len(dates)==8 and [t.hour for t in dates]==[13]+[12]*7
    assert family("nonfarm-payrolls|average-hourly-earnings-mm")=="labor"
    assert family("consumer-price-index|real-earnings-mm")=="mixed"
    assert family("")=="none"


@pytest.mark.parametrize("times,reason",[
    ([-1000,0,1000,2000,3000,4000],"ok"),
    ([-1001,0,1000,2000,3000,4000],"first"),
    ([-1,0,1001,2000,3000,4000],"interior"),
    ([-1,0,1000,2000,3000,3999,5000],"tail"),
    ([0,1000],"no_prior"),([-1,5000],"empty")])
def test_gaps(times,reason):
    ticks=[(t,100+i,101+i) for i,t in enumerate(times)]
    w=inspect_window(ticks,0,5)
    assert check(w,1000)==reason
    assert (w["peak"] if reason=="ok" else None)==jump(ticks,0)


def test_combined_boundary_and_pairing():
    ticks=[(-600,10,11),(500,12,13),(500,11,12),(999,11,12)]
    w=inspect_window(ticks,0,1)
    assert check(w,1000)=="first"
    assert check(w,2000)=="ok"
    a=[dict(windows={"1":[w,w]})]
    assert delta(a,1,1000)["n"]==0
    assert delta(a,1,2000)["mean"]==0


def test_corrupt():
    with pytest.raises(ValueError):
        inspect_window([(-1,1,2),(0,3,2)],0,5)
