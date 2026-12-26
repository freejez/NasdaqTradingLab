import sqlite3
import pytest
import scripts.liquidity_recovery as r
from scripts.liquidity_recovery import START,BLOCK,Recovery,pl,np


def empty():
    return pl.DataFrame(schema={"time_msc":pl.Int64,"bid":pl.Float64,"ask":pl.Float64})


def test_stale_writer(tmp_path):
    path=tmp_path/"replay.sqlite"
    a=Recovery(path,"ok",None)
    b=Recovery(path,"ok",None)
    a.step(empty(),START,START+BLOCK,None)
    a.db.close()
    with pytest.raises(ValueError,match="stale"):
        b.step(empty(),START,START+BLOCK,None)
    with pytest.raises(ValueError,match="configuration"):
        Recovery(path,"other",None)


def test_incomplete_schedule_and_rollback(tmp_path):
    path=tmp_path/"case.sqlite"
    a=Recovery(path,"ok",None)
    a.clock.beat(START+1000,START+999,.2)
    with pytest.raises(ValueError,match="schedule"):
        a.persist(0,START+BLOCK,0,0,0)
    a.db.rollback()
    a.db.close()
    b=Recovery(path,"ok",None)
    assert b.block==0 and not b.clock.pending
    assert b.db.execute("SELECT COUNT(*) FROM signals").fetchone()[0]==0
    b.db.close()


def test_restore_tick_and_pending(tmp_path):
    path=tmp_path/"case.sqlite"
    a=Recovery(path,"ok",None)
    t=START+BLOCK
    a.clock.beat(t,t-1,.35)
    a.queue=[[t+361000,t,t+61000]]
    a.stream.cut=t
    a.stream.cool={"group":t+60000}
    a.stream.tail=pl.DataFrame(dict(time_msc=[t-1],bid=[100.],ask=[101.]))
    a.persist(1,t,1,0,0)
    a.db.close()
    b=Recovery(path,"ok",None)
    assert b.stream.tail.equals(a.stream.tail) and b.stream.cool==a.stream.cool
    assert b.pos==1 and b.queue==a.queue
    class Fixture:
        def truth(self,s):
            assert s==t
            return 1
    b.step(empty(),START,t+BLOCK,Fixture())
    assert not b.queue and not b.clock.pending
    assert b.db.execute("SELECT truth FROM feedback").fetchone()==(None,)
    b.db.close()


def test_malformed_cursor(tmp_path):
    path=tmp_path/"case.sqlite"
    a=Recovery(path,"ok",None)
    a.step(empty(),START,START+BLOCK,None)
    a.db.execute("UPDATE cursor SET schedule='[[1,2,3]]'")
    a.db.commit()
    a.db.close()
    with pytest.raises(ValueError,match="schedule"):
        Recovery(path,"ok",None)


def test_synthetic_stream(tmp_path):
    model=r.li.load()
    t=START+np.arange(7200)*250
    mid=20000+np.random.default_rng(42).normal(size=len(t)).cumsum()
    q=pl.DataFrame(dict(time_msc=t,bid=mid-1,ask=mid+1))
    class Labels:
        def end(self,s):
            return s+61000
        def truth(self,s):
            return 0
    outputs=[]
    for restart in (False,True):
        path=tmp_path/str(restart)
        a=Recovery(path,"ok",model)
        a.step(q.head(3600),START,START+BLOCK,Labels())
        if restart:
            a.db.close()
            a=Recovery(path,"ok",model)
        a.step(q.tail(3600),START,START+2*BLOCK,Labels())
        outputs.append([a.db.execute("SELECT * FROM "+table+" ORDER BY 1").fetchall() for table in ("signals","feedback")])
        a.db.close()
    assert len(outputs[0][0])>1 and outputs[0]==outputs[1]


def test_outage_starts_after_last_visible_signal(tmp_path,monkeypatch):
    a=Recovery(tmp_path/"fault.sqlite","config",None)
    left=START+14*3600000
    signal=left+8000
    for cut in range(START+BLOCK,left+1,BLOCK):
        a.step(empty(),START,cut,None,True)
    q=pl.DataFrame(dict(time_msc=[signal-1,r.GAP-1,r.GAP+5],bid=[100.]*3,ask=[101.]*3))
    def select(self,block,cut):
        assert block["time_msc"].max()<r.GAP
        return pl.DataFrame({r.T:[signal]})
    monkeypatch.setattr(r.st.Stream,"candidates",select)
    monkeypatch.setattr(r.st.ticks,"prepare",lambda x:x)
    monkeypatch.setattr(r.li.study,"score",lambda model,x:np.array([.3]))
    class Labels:
        def end(self,t):
            return t+61000
        def truth(self,t):
            return 1
    a.step(q,START,left+BLOCK,Labels(),True)
    assert a.db.execute("SELECT t,forecast FROM signals").fetchall()==[(signal,.3)]
    assert a.db.execute("SELECT truth FROM feedback").fetchall()==[(None,)]
    a.db.close()

