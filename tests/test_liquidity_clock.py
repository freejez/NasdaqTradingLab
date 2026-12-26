import pytest
import sqlite3
from scripts.liquidity_clock import Clock,START,DAY


def test_pending_restart_and_duplicates(tmp_path):
    path=tmp_path/"clock.sqlite"
    t=START+1000
    a=Clock(path,"v1")
    assert a.beat(t,t-1,.25)==.25
    a.db.close()
    with pytest.raises(ValueError):
        Clock(path,"v2")
    b=Clock(path,"v1")
    assert b.beat(t,t-1,.25) is None
    with pytest.raises(ValueError):
        b.beat(t,t-1,.30)
    assert b.db.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]==0
    assert b.db.execute("SELECT COUNT(*) FROM signals").fetchone()[0]==1
    b.observe(t,t+61000,t+64000,1)
    with pytest.raises(ValueError):
        b.observe(t,t+61000,t+64000,1)
    b.db.close()


def test_outage_and_recovery(tmp_path):
    c=Clock(tmp_path/"events","x")
    t=START+1000
    c.beat(t,t-10,.2)
    c.beat(t+1000,missing=True)
    assert c.beat(t+2000,t+1999,.2) is None
    for i in range(3,123):
        if i==62:
            c.observe(t,t+61000,t+62000,1)
        c.beat(t+1000*i,t+1000*i-1)
    assert c.beat(t+123000,t+122990,.3)==.3
    assert c.shadow.history[t][2] is None
    assert c.outages==1
    c.db.close()


def test_silence_late_and_missing_beats(tmp_path):
    c=Clock(tmp_path/"events","x")
    t=START+1000
    c.beat(t,t-10)
    for i in range(1,32):
        c.beat(t+1000*i)
    assert c.outages==1 and c.empty==31
    for stamp,quote in [(t+30000,None),(t+32000,t),(t+33000,None)]:
        with pytest.raises(ValueError):
            c.beat(stamp,quote)
    c.db.close()


def test_midnight_and_receipt_cutoff(tmp_path):
    c=Clock(tmp_path/"events","x")
    t=START+DAY-3000
    c.beat(t,t-1,.3)
    c.beat(t+4000,t+3999)
    c.observe(t,t+61000,t+63000,0)
    assert c.shadow.history[t][1]==t+63000
    assert not c.pending
    c.db.close()


def test_no_feedback_leak(tmp_path):
    c=Clock(tmp_path/"events","x")
    t=START+1000
    c.beat(t,t-1,.4)
    with pytest.raises(ValueError):
        c.observe(t,t+62000,t+61000,1)
    with sqlite3.connect(tmp_path/"events") as reader:
        assert reader.execute("SELECT forecast FROM signals").fetchone()==(.4,)
    c.db.close()


def test_closing_boundary(tmp_path,monkeypatch):
    import scripts.liquidity_clock as m
    path=tmp_path/"scores_4096.parquet"
    t=m.sh.STOP-31000
    m.pl.DataFrame(dict(signal=[t],raw=[.4],forecast=[.4],ending=[-1],truth=[float("nan")])).write_parquet(path)
    ref=tmp_path/"predictions.parquet"
    m.pl.DataFrame({m.T:[t],"Nominal":[.4],"delay5":[.4]}).write_parquet(ref)
    m.d.atomic(tmp_path/"config.json",dict(sha=m.v.sha(path)))
    m.d.atomic(tmp_path/"complete.json",dict(sha=m.v.sha(ref)))
    monkeypatch.setattr(m,"SOURCE",tmp_path)
    monkeypatch.setattr(m.sh,"SOURCE",tmp_path)
    for k in ["Nominal","delay5"]:
        c=Clock(tmp_path/(k+".sqlite"),m.v.sha(tmp_path/"config.json")+k)
        c.beat(t,t-1,.4)
        for i in range(1,31):
            c.beat(t+i*1000)
        c.commit()
        c.db.close()
    m.finish(tmp_path,tmp_path)
    assert m.pd.read_csv(tmp_path/"pending.csv").reason.tolist()==["expiry","expiry"]
