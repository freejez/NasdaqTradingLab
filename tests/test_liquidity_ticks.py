import pytest
import scripts.liquidity_ticks as r
from scripts.liquidity_ticks import pl,np,T,START


def test_invalid_quote_and_order():
    q=pl.DataFrame(dict(time_msc=[START,START+1],bid=[1.,1.],ask=[2.,2.]))
    r.validate(q,START)
    for bad in [q.reverse(),q.with_columns(pl.lit(.5).alias("ask")),q.with_columns(pl.lit(np.nan).alias("bid"))]:
        with pytest.raises(ValueError):
            r.validate(bad,START)


def test_readiness():
    t=np.r_[np.arange(150)*1000,200000+np.arange(150)*1000]+START
    assert r.readiness(t,START+np.array([130000,340000]))==1
    for s in [150001,210000]:
        with pytest.raises(ValueError):
            r.readiness(t,np.array([START+s]))


def test_synthetic_ticks():
    t=START+np.arange(12000)*250
    mid=20000+np.random.default_rng(42).normal(size=len(t)).cumsum()
    q=pl.DataFrame(dict(time_msc=t,bid=mid-1,ask=mid+1))
    x=r.li.eligible(q)
    assert len(x)>1
    cut=int(x[T][-1])
    assert r.li.prefix_row(q.filter(pl.col("time_msc")<cut),cut).equals(x.tail(1))
    assert np.diff(x[T].to_numpy()).min()>=62000
    z=r.prepare(x)
    np.testing.assert_allclose(z.select(r.ar.FULL).tail(1).to_numpy(),
                               r.li.prepare(x.tail(1)).select(r.ar.FULL).to_numpy())


def test_reserved_guard():
    with pytest.raises(ValueError):
        r.process("2026-10-01",None)
