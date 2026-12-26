import sqlite3

from scripts.shadow_dashboard import liquidity, publish


def test_delivery_gate_and_wire(tmp_path):
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE delivery(stamp INTEGER PRIMARY KEY, arrival, missing, status);
        CREATE TABLE signals(t INTEGER PRIMARY KEY, forecast, reason);
        INSERT INTO delivery VALUES(10000,13000,0,'ready');
        INSERT INTO signals VALUES(10000,0.125,'ready');
        INSERT INTO delivery VALUES(16000,16000,1,'missing');
        INSERT INTO delivery VALUES(17000,17000,0,'rebuilding');
        INSERT INTO delivery VALUES(18000,18000,0,'ready');
        INSERT INTO signals VALUES(18000,1.1,'ready');
    """)
    assert liquidity(db,12999)[0]=="waiting"
    risk=liquidity(db,13000)
    assert risk==("ready",10000,0.125)
    macro=dict(at=13000, health={"bea":"OK"}, alerts=[],
               upcoming=dict(scheduled_ms=30000,title="GDP\r\nRelease"))
    publish(tmp_path,macro,risk,"NAS100.r")
    path=tmp_path/"NTL_dashboard.txt"
    assert path.read_text().splitlines()==["NTL29|NAS100.r","13000","ready","10000","12.50%",
                                           "30000","GDP Release","bea=OK","-"]
    for now,state in [(15000,"stale"),(16000,"missing"),(17000,"rebuilding"),(18000,"no_score")]:
        result=liquidity(db,now)
        assert result[0]==state and result[2] is None
        publish(tmp_path,dict(macro,at=now),result,"NAS100.r")
        assert path.read_text().splitlines()[4]=="-"
    db.close()


def test_no_receiver():
    assert liquidity(None,123)==("offline",None,None)


def test_loss_reconnect_and_binding(tmp_path):
    import pytest
    from scripts.dashboard_cadence import display
    risk = ("ready",10000,0.2)
    def read(now,at,chart="NAS100.r"):
        return display(now,at,risk,"NAS100.r",chart)
    assert read(10000,None)==("offline",None)
    assert read(10000,10000)==("connected",10000)
    assert read(10000,10000,"NAS100")==("connected",None)
    assert read(10000,11000)==("offline",None)
    assert read(15000,10000)==("connected",None)
    assert read(20000,10000)==("offline",None)
    assert read(21000,21000)==("connected",None)
    assert display(22000,22000,("ready",22000,0.1),"NAS100","NAS100")==("connected",22000)
    with pytest.raises(ValueError):
        publish(tmp_path,{},risk,"NONE")


def test_phase_loss():
    from scripts.dashboard_cadence import simulate
    times=[10000,11000,12000]
    states=[("ready",10000,0.1),("no_score",11000,None),("ready",12000,0.2)]
    assert simulate(times,states,2000,1000,0)==(1,0)
    assert simulate(times,states,1000,0,0)==(2,0)
