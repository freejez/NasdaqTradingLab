import sqlite3
import pytest
import scripts.liquidity_durable as r
from scripts.liquidity_durable import START,Publisher,new_path,advance,DELAY


def test_entry_exit_boundaries():
    p=new_path(START,2.)
    assert advance(p,[(START+199,1.,10.),(START+200,2.,4.)],START+1000) is None
    assert advance(p,[(START+30200,2.,4.)],START+31000) is None
    assert advance(p,[(START+60200,2.,5.),(START+60201,2.,10.)],START+61000)==[
        START+60200+DELAY,START,START+60200,1]


def test_exit_after_end_excluded():
    p=new_path(START,2.)
    result=advance(p,[(START+2000,1.,3.),(START+32000,1.,3.),
                      (START+60000,1.,3.),(START+62001,1.,8.)],START+63000)
    assert result[-1]==0 and result[2]==START+62000


@pytest.mark.parametrize("times",[[2001],[500,30501,60500],[500,30500,58499],[]])
def test_invalid_timing(times):
    result=advance(new_path(START,2.),[(START+t,1.,3.) for t in times],START+63000)
    assert result==[START+62000,START,START+62000,None]


def test_pending_persisted_and_replayed_once(tmp_path):
    path=tmp_path/"test.sqlite"
    pub=Publisher(path,"key")
    t=START+1000
    packet=[(t-1,2.,4.)]
    assert pub.step(t,packet,.3)==.3
    with sqlite3.connect(path) as reader:
        assert reader.execute("SELECT forecast FROM signals").fetchone()==(.3,)
        assert reader.execute("SELECT count(*) FROM feedback").fetchone()==(0,)
    for i in range(1,362):
        cut=t+i*1000
        pub.step(cut,[(cut-500,1.,4.)])
        if i in (27,100):
            pub.commit()
            pub.db.close()
            pub=Publisher(path,"key")
            assert pub.step(t,packet,.3) is None
            with pytest.raises(ValueError):
                pub.step(t,packet,.6)
    assert pub.db.execute("SELECT ending,truth FROM feedback").fetchall()==[(t+60500,1)]
    assert not pub.c.pending
    pub.db.close()


def test_stale_writer(tmp_path):
    path=tmp_path/"test.sqlite"
    a=Publisher(path,"a")
    b=Publisher(path,"a")
    t=START+1000
    a.step(t,[(t-1,2.,4.)],.3)
    b.step(t,[])
    with pytest.raises(ValueError,match="stale"):
        b.step(t+1000,[(t,2.,4.)],.2)
    assert a.db.execute("SELECT count(*) FROM signals").fetchone()==(1,)
    a.db.close()
    b.db.close()


def test_synthetic_tick_stream(tmp_path):
    t=START+1000
    a=Publisher(tmp_path/"s","x")
    for i in range(500):
        cut=t+i*1000
        a.step(cut,[(cut-999,1.,3.),(cut-300,1.,4. if i%2 else 3.)],.25 if i%62==0 else None)
    assert a.db.execute("SELECT truth FROM feedback").fetchall()==[(1,),(1,),(1,)]
    a.db.close()
