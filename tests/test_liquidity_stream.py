import pytest
import scripts.liquidity_stream as r
from scripts.liquidity_stream import np,pl,START,Stream


def quotes(n):
    t=START+np.arange(n)*250
    mid=20000+np.random.default_rng(42).normal(size=n).cumsum()
    return pl.DataFrame(dict(time_msc=t,bid=mid-1,ask=mid+1))


def test_short_warmup_and_gap():
    q=quotes(200)
    engine=Stream(None)
    assert not engine.consume(q,START)
    later=q.with_columns(pl.col("time_msc")+150000)
    assert not engine.consume(later,START,True)
    assert engine.gaps==1 and engine.tail is None


def test_order_and_cap():
    engine=Stream(None)
    q=quotes(200)
    engine.consume(q,START)
    with pytest.raises(ValueError):
        engine.consume(q,START)
    with pytest.raises(ValueError):
        Stream(None).consume(quotes(8193),START)


def test_partial_second_and_restart():
    q=quotes(16000)
    model=r.li.load()
    def run(size):
        engine=Stream(model)
        output=[]
        for i in range(0,len(q),size):
            output.extend(engine.consume(q.slice(i,size),START,i+size>=len(q)))
            if engine.tail is not None:
                assert engine.tail["time_msc"][0]>=engine.cut-r.SPAN
                state=engine.snapshot()
                engine=Stream(model)
                engine.restore(*state)
        return output
    a,b=run(1873),run(5501)
    assert len(a)>1 and a==b
    x=r.li.eligible(q)
    assert [row[0] for row in a]==x[r.T].to_list()
    np.testing.assert_array_equal([row[1] for row in a],r.li.study.score(model,r.ticks.prepare(x)))


def test_incompatible_resume(tmp_path):
    import sqlite3
    with sqlite3.connect(tmp_path/"stream_4096.sqlite") as db:
        db.execute("CREATE TABLE checkpoint(id INTEGER PRIMARY KEY, config TEXT, day INTEGER, pos INTEGER, state TEXT, tail BLOB)")
        db.execute("INSERT INTO checkpoint VALUES(1,'old',0,0,'',NULL)")
    with pytest.raises(ValueError,match="incompatible"):
        r.replay(tmp_path,{"days":[]},4096,None)
