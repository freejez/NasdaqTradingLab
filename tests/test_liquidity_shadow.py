import sqlite3
import pytest
import scripts.liquidity_shadow as s
from scripts.liquidity_shadow import START,H,Shadow


def test_strict_receipt_and_reset():
    a=Shadow()
    for i in range(100):
        t=START+i*10000
        a.predict(t,.1)
        a.observe(t,t+100,t+100 if i<99 else START+H,1)
    assert a.predict(START+H,.1)==.1 and a.n==99
    assert a.predict(START+2*H,.1)>.1 and a.n==100
    assert a.predict(s.d.stamp("2026-04-01"),.1)==.1 and a.n==0


def test_rejections():
    a=Shadow()
    a.predict(START,.2)
    with pytest.raises(ValueError):
        a.predict(START,.2)
    with pytest.raises(ValueError):
        a.observe(START,START+60,START+50,0)
    a.observe(START,START+60,START+70,0)
    with pytest.raises(ValueError):
        a.observe(START,START+60,START+80,0)
    with pytest.raises(ValueError):
        a.predict(START+65,.5)
    with pytest.raises(ValueError):
        a.predict(s.STOP,.1)


def test_gap_and_expiry():
    a=Shadow()
    assert a.predict(START,.3,False) is None
    with pytest.raises(ValueError):
        a.observe(START,START+10,START+10,1)
    a.predict(START+20,.3)
    a.observe(START+20,START+30,START+30,None)
    a.predict(START+H,.3)
    assert a.n==0
    a.predict(START+s.W+2*H,.3)
    assert len(a.history)==1


def test_restart_pending_and_rollback(tmp_path):
    items=[]
    for i in range(101):
        t=START+10000*i
        items.extend([(t,1,t,.2,True),(t+500,0,t,1.,True)])
    items.append((START+H,1,START+H,.2,True))
    path=tmp_path/"restart.sqlite"
    assert s.chunk(path,"a",items,101)==101
    with pytest.raises(ValueError):
        s.chunk(path,"b",items,101)
    with pytest.raises(ValueError):
        s.chunk(path,"a",items[:103]+[items[102]],100)
    assert s.chunk(path,"a",items,200)==len(items)
    full=tmp_path/"full.sqlite"
    s.chunk(full,"a",items,300)
    def read(p):
        db=sqlite3.connect(p)
        try:
            return db.execute("SELECT * FROM journal ORDER BY seq").fetchall()
        finally:
            db.close()
    assert read(path)==read(full)
    assert read(path)[-1][5]>.2
