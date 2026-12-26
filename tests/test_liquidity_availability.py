import pytest
import scripts.liquidity_availability as r
from scripts.liquidity_availability import Receiver,Guard,START,availability


def test_deadline_release_and_quarantine():
    q=Receiver(0)
    assert q.receive(2000,2000,[])==[]
    assert q.receive(3000,3000,[])==[]
    assert q.expire(4000)==[]
    assert q.receive(4001,1000,[])==[(1000,None),(2000,[]),(3000,[])]
    assert q.rejected==1
    assert q.receive(4100,4000,[])==[(4000,[])]
    with pytest.raises(ValueError):
        q.expire(4099)


def test_late_within_limit():
    q=Receiver(0)
    q.receive(2000,2000,[2])
    assert q.receive(4000,1000,[1])==[(1000,[1]),(2000,[2])]


def test_closure_evidence():
    assert availability(1,None,32000,[],[(0,50000,"NAS100","notice")])[0]=="silent"
    assert availability(1,None,32000,[],[(0,50000,"NAS100.r","")])[0]=="silent"
    assert availability(1,None,32000,[],[(0,50000,"NAS100.r","notice")])[0]=="closed"
    assert availability(None,0,51000,[])[0]=="silent"


def test_repeated_gap_resets_guard():
    state,ready=availability(1,None,32000,[(31000,1.,2.)])
    assert state=="rebuilding" and ready==31000+r.st.SPAN
    state,again=availability(31000,ready,64000,[(63000,1.,2.)])
    assert again>ready
    assert availability(again-1500,again,again,[(again-1,1.,2.)])==("ready",None)


def test_missing_packet_invalidation_and_restart(tmp_path):
    path=tmp_path/"fault.sqlite"
    pub=Guard(path,"k")
    t=START+1000
    assert pub.timed(t,[(t-1,1.,2.)],.2)==.2
    pub.timed(t+1000,None)
    pub.db.close()
    pub=Guard(path,"k")
    assert pub.c.rebuild==0
    for i in range(2,1024):
        cut=t+i*1000
        score=pub.timed(cut,[(cut-1,1.,2.)],.3 if i in (180,1023) else None)
    assert pub.suppressed==[(t+180000,"rebuilding")]
    assert score==.3
    assert pub.db.execute("SELECT truth FROM feedback").fetchall()==[(None,)]
    pub.db.close()


def test_terminal_silence(tmp_path):
    pub=Guard(tmp_path/"tail.sqlite","k")
    pub.timed(START+1000,[(START+999,1.,2.)])
    for i in range(2,120):
        pub.timed(START+i*1000,[])
    assert pub.state=="silent"
    assert [s for _,s,_ in pub.transitions]==["ready","silent"]
    pub.db.close()


def test_synthetic_incremental_reorder(tmp_path):
    pub=Guard(tmp_path/"incremental.sqlite","k",r.li.load())
    n=250
    q=Receiver(START)
    mid=r.np.random.default_rng(42).normal(size=n*4).cumsum()+20000
    ticks=r.pl.DataFrame(dict(time_msc=START+r.np.arange(n*4)*250,bid=mid-1,ask=mid+1))
    inputs=r.dr.packets(ticks,START,START+n*1000)
    for at,t,packet in sorted((t+3000 if t==START+145000 else t,t,p) for t,p in inputs):
        for stamp,p in q.receive(at,t,packet):
            pub.timed(stamp,p)
    assert q.peak==2 and q.rejected==0
    assert [t for t,_ in pub.raw]==r.li.eligible(ticks)[r.T].to_list()
    assert pub.raw
    pub.db.close()
