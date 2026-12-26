import pytest
from scripts.independent_shocks import inputs,verify,pl,T,NAMES


def test_month_guard():
    assert len(inputs(9))==len(inputs(10))==22
    with pytest.raises(ValueError):
        inputs(12)


def test_verification():
    x={T:[1000,61000,121000],"label":[1.,0.,float("nan")]}
    stats={"scored":2}
    for name in NAMES:
        x[name+"_fire"]=[True,True,True]
        x[name+"_60"]=[.8,.4,.7]
        stats.update({name+"_alerts":2,name+"_false":1,name+"_loss":.2})
    verify(pl.DataFrame(x),stats)
    x[T][1]=60999
    with pytest.raises(ValueError):
        verify(pl.DataFrame(x),stats)
