import sqlite3
import pytest
import scripts.liquidity_receiver as r
from scripts.liquidity_receiver import Persistent,BEGIN


def packet(i):
    return [(BEGIN+i*1000-1,100.,101.)]


def test_waiting_restart_and_conflict(tmp_path):
    db=tmp_path/"test.sqlite"
    a=Persistent(db,"v1",BEGIN)
    args=(1,BEGIN+2000,BEGIN+2000,packet(2))
    assert a.ingest(*args)
    a.db.close()
    b=Persistent(db,"v1",BEGIN)
    assert b.r.waiting=={BEGIN+2000:packet(2)}
    assert not b.ingest(*args)
    with pytest.raises(ValueError,match="conflicting"):
        b.ingest(1,BEGIN+2000,BEGIN+2000,[])
    b.ingest(2,BEGIN+4000,BEGIN+1000,packet(1))
    assert not b.r.waiting and b.r.next==BEGIN+3000
    assert b.db.execute("SELECT COUNT(*) FROM delivery").fetchone()==(2,)
    b.db.close()


def test_expiry_after_restart(tmp_path):
    db=tmp_path/"test.sqlite"
    a=Persistent(db,"test",BEGIN)
    a.ingest(1,BEGIN+2000,BEGIN+2000,packet(2))
    a.ingest(2,BEGIN+4000)
    a.db.close()
    b=Persistent(db,"test",BEGIN)
    b.ingest(3,BEGIN+4001,alert="synthetic")
    assert b.db.execute("SELECT missing FROM delivery ORDER BY stamp").fetchall()==[(1,),(0,)]
    b.ingest(4,BEGIN+4100,BEGIN+1000,packet(1))
    assert b.r.rejected==1
    assert b.db.execute("SELECT count(*) FROM alerts").fetchone()==(1,)
    b.db.close()


def test_failed_arrival_rolls_back(tmp_path):
    path=tmp_path/"test.sqlite"
    a=Persistent(path,"t",BEGIN)
    a.ingest(1,BEGIN+2000,BEGIN+2000,packet(2))
    with pytest.raises(ValueError,match="conflicting"):
        a.ingest(2,BEGIN+2500,BEGIN+2000,[],alert="failed")
    b=Persistent(path,"t",BEGIN)
    assert b.seq==1 and b.r.last==BEGIN+2000
    assert b.db.execute("SELECT count(*) FROM alerts").fetchone()==(0,)
    b.db.close()


def test_stale_writer_while_no_packet_released(tmp_path):
    path=tmp_path/"test.sqlite"
    a=Persistent(path,"k",BEGIN)
    b=Persistent(path,"k",BEGIN)
    a.ingest(1,BEGIN+2000,BEGIN+2000,[])
    with pytest.raises(ValueError,match="stale"):
        b.ingest(1,BEGIN+1000,BEGIN+1000,[])
    a.db.close()
    with pytest.raises(ValueError):
        Persistent(path,"k",BEGIN+1000)
    with pytest.raises(ValueError):
        Persistent(path,"other",BEGIN)


def test_validate_before_buffer(tmp_path):
    a=Persistent(tmp_path/"test.sqlite","k",BEGIN)
    with pytest.raises(ValueError):
        a.ingest(2,BEGIN+2000,BEGIN+2000,[])
    with pytest.raises(ValueError):
        a.ingest(1,BEGIN+2000,BEGIN+2000,packet(1))
    with pytest.raises(ValueError):
        a.ingest(1,BEGIN+2000,BEGIN+2000,[(BEGIN+1500,100.,99.)])
    assert not a.r.waiting
    a.db.close()


def test_corrupt_watermark(tmp_path):
    path=tmp_path/"test.sqlite"
    a=Persistent(path,"k",BEGIN)
    a.ingest(1,BEGIN+1000,BEGIN+1000,packet(1))
    a.db.close()
    with sqlite3.connect(path) as db:
        db.execute("UPDATE receiver SET payload=json_set(payload,'$.next',0)")
    with pytest.raises(ValueError,match="disagree"):
        Persistent(path,"k",BEGIN)
