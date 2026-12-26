from datetime import datetime,timezone
import json
import pytest
import scripts.macro_archive as m
from scripts.macro_formats import ical_time,parse,millis


def event(uid="a",stamp="20270108T083000",title="Payrolls",seq=0,status="CONFIRMED"):
    return (f"BEGIN:VEVENT\nUID:{uid}\nSUMMARY:{title}\nDTSTART;TZID=America/New_York:{stamp}\n"
            f"SEQUENCE:{seq}\nSTATUS:{status}\nEND:VEVENT\n")


def ics(*rows):
    return ("BEGIN:VCALENDAR\nVERSION:2.0\n"+"".join(rows)+"END:VCALENDAR\n").encode()


def rss(title="Announcement",body="v1"):
    return (f"<rss><channel><item><title>{title}</title><guid>press/1</guid><description>{body}</description>"
            "<pubDate>Fri, 08 Jan 2027 08:15:00 -0500</pubDate></item></channel></rss>").encode()


T=ical_time("20270108T133000Z",None)


@pytest.fixture
def store(tmp_path):
    db=m.connect(tmp_path/"events.sqlite")
    yield db,tmp_path
    db.close()


def snap(root,data,at,name="bls"):
    return m.feeds.archive(name,data,datetime.fromtimestamp(at/1000,timezone.utc),root)


def test_dst_and_folding():
    assert ical_time("20270315T083000","US/Eastern")==ical_time("20270315T123000Z",None)
    assert ical_time("20270312T083000","US-Eastern")==ical_time("20270312T133000Z",None)
    e=parse(ics(event(title="First\\, Sec\r\n ond")),True)["a"]
    assert e["title"]=="First, Second"
    for stamp in ("20270314T023000","20271107T013000","20270108"):
        with pytest.raises(ValueError):
            ical_time(stamp,"America/New_York")
    with pytest.raises(ValueError):
        ical_time("20270108T083000",None)
    with pytest.raises(ValueError):
        millis(datetime(2027,1,1))


def test_immutable_revisions_and_causality(store):
    db,path=store
    first=snap(path,ics(event()),T-50000)
    assert m.ingest(db,first,lambda:T-40000)[0]["change"]=="new"
    assert not m.ingest(db,first)
    assert not m.ingest(db,snap(path,ics(event()),T-35000),lambda:T-34000)
    change=snap(path,ics(event(stamp="20270108T093000",seq=1)),T-30000)
    assert m.ingest(db,change,lambda:T-20000)[0]["change"]=="rescheduled"
    assert not m.observe(db,T-40000)["events"]
    assert m.observe(db,T-20000)["events"][0]["scheduled_ms"]==T
    assert m.observe(db,T-19999)["events"][0]["scheduled_ms"]==T+3600000
    assert db.execute("SELECT COUNT(*) FROM revisions").fetchone()[0]==2
    assert db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]==3
    assert m.shadow_alert(path/"events.sqlite",T-21000)
    assert not m.shadow_alert(path/"events.sqlite",T-19000)


def test_unlisted_distinct_from_cancelled(store):
    db,path=store
    m.ingest(db,snap(path,ics(event(),event("b",title="B")),T-5000),lambda:T-4000)
    updates=m.ingest(db,snap(path,ics(event(status="CANCELLED")),T-3000),lambda:T-2000)
    assert {e["change"] for e in updates}=={"unlisted","cancelled"}
    assert not m.observe(db,T-1000)["events"]


def test_merge_keeps_provenance(store):
    db,path=store
    for name in ["bls","bea"]:
        m.ingest(db,snap(path,ics(event(),event()),T-5000,name),lambda:T-4000)
    events=m.observe(db,T-1000)["events"]
    assert len(events)==1 and len(events[0]["sources"])==2


def test_rss_body_revision(store):
    db,path=store
    for name in ("fed","speeches","eia"):
        m.ingest(db,snap(path,rss(),T-5000,name),lambda:T-4000)
    alerts=m.ingest(db,snap(path,rss(body="revised"),T-3000,"fed"),lambda:T-2000)
    assert alerts[0]["change"]=="updated"
    item=m.observe(db,T)["events"][0]
    assert item["scheduled_ms"] is None and item["published_ms"]==T-900000
    assert len(item["sources"])==3


def test_bad_input_and_rollback(store):
    db,path=store
    m.ingest(db,snap(path,ics(event(seq=2)),T-5000),lambda:T-4000)
    for payload in [ics(event(),event(title="conflict")),ics(event("b"),event(seq=1)),
                    ics(event().replace("END:VEVENT","RRULE:FREQ=DAILY\nEND:VEVENT"))]:
        with pytest.raises(ValueError):
            m.ingest(db,snap(path,payload,T-3000),lambda:T-2000)
    with pytest.raises(ValueError):
        m.ingest(db,snap(path,ics(event()),T-6000))
    assert db.execute("SELECT COUNT(*) FROM revisions").fetchone()[0]==1
    assert db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]==1
    with pytest.raises(ValueError):
        parse(b"<!DOCTYPE rss><rss/>",False)


def test_tampering_and_source_failure(tmp_path,monkeypatch):
    db=m.connect(tmp_path/"index.sqlite")
    path=snap(tmp_path,ics(event()),T-6000)
    (path/"calendar.ics").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        m.ingest(db,path)
    def fetch(name,root):
        if name=="bls":
            raise OSError("offline")
        return snap(root,rss(),T-5000,name)
    monkeypatch.setattr(m.feeds,"collect",fetch)
    monkeypatch.setattr(m,"now_ms",lambda:T-2000)
    result=m.sync(db,tmp_path,["bls","fed"])
    assert "error" in result[0] and len(result[1]["alerts"])==1
    assert m.observe(db,T)["health"]["bls"]["last_failure_ms"]==T-2000
    db.close()


def test_clock_guard_and_html(store):
    db,path=store
    with pytest.raises(ValueError):
        m.ingest(db,snap(path,ics(event()),T),lambda:T-1)
    assert db.execute("SELECT count(*) FROM snapshots").fetchone()[0]==0
    with pytest.raises(ValueError):
        snap(path,b"<html>not an event",T)


def test_shadow_receiver(tmp_path):
    from scripts.liquidity_receiver import Persistent
    begin=1788270300000
    db=m.connect(tmp_path/"macro.sqlite")
    m.ingest(db,snap(tmp_path,ics(event(stamp="20260901T095000")),begin-2000),lambda:begin-1000)
    db.close()
    r=Persistent(tmp_path/"receiver.sqlite","fixture",begin)
    alert=m.shadow_alert(tmp_path/"macro.sqlite",begin+1000)
    assert json.loads(alert)["events"][0]["scheduled_ms"]==begin+300000
    r.ingest(1,begin+1000,begin+1000,[],alert)
    assert not r.ingest(1,begin+1000,begin+1000,[],alert)
    assert r.db.execute("SELECT count(*) FROM alerts").fetchone()[0]==1
    assert not r.db.execute("SELECT count(*) FROM signals").fetchone()[0]
    r.db.close()


def test_fixture_not_imported(store):
    db,root=store
    p=snap(root,ics(event()),T-5000)
    (p/"fixture_only.json").write_text("{}")
    with pytest.raises(ValueError,match="fixture excluded"):
        m.ingest(db,p)


def test_all_collectors_mocked_transport(store,monkeypatch):
    from io import BytesIO
    db,root=store
    class Reply(BytesIO):
        status=200
        def geturl(self):
            return self.url
    class Transport:
        def open(self,req,timeout):
            assert timeout==30
            name=next(k for k,url in m.feeds.FEEDS.items() if url==req.full_url)
            reply=Reply(ics(event()) if name in m.feeds.CALENDARS else rss())
            reply.url=req.full_url
            return reply
    monkeypatch.setattr(m.feeds,"build_opener",lambda handler:Transport())
    result=m.sync(db,root,m.feeds.FEEDS)
    assert len(result)==5 and all(len(r["alerts"])==1 for r in result)
    assert len(m.sync(db,root,m.feeds.FEEDS,False))==5
    assert db.execute("SELECT COUNT(*) FROM revisions").fetchone()[0]==5


def test_bad_file_does_not_block_next_snapshot(store):
    db,root=store
    old=snap(root,ics(event()),900000000)
    (old/"calendar.ics").write_bytes(b"corrupt")
    snap(root,ics(event()),1000000000)
    result=m.sync(db,root,["bls"],False)
    assert sum("error" in r for r in result)==1
    assert sum(len(r.get("alerts",[])) for r in result)==1


def test_rss_unchanged_id_after_rotation(store):
    db,path=store
    for i,body in enumerate([rss(),rss().replace(b"press/1",b"press/2"),rss()]):
        changes=m.ingest(db,snap(path,body,T-9000+i*1000,"fed"),lambda:T-3000)
    assert not changes
    assert db.execute("SELECT count(*) FROM revisions").fetchone()[0]==2

def test_monitor_leads_retry_and_receiver(tmp_path):
    from scripts import macro_monitor as mon
    from scripts.liquidity_receiver import Persistent
    begin=1788270300000
    path=tmp_path/"macro.sqlite"
    ledger=tmp_path/"ledger.sqlite"
    db=m.connect(path)
    m.ingest(db,snap(tmp_path,ics(event(stamp="20260901T095000")),begin-2000),lambda:begin)
    db.close()
    assert not mon.tick(path,ledger,begin)["upcoming"]
    first=mon.tick(path,ledger,begin+1000)
    assert first["alerts"][-1]["minutes"]==5
    r=Persistent(tmp_path/"receiver.sqlite","fixture",begin)
    for accepted in (True,False):
        payload=mon.annotation(mon.tick(path,ledger,begin+1000))
        assert bool(r.ingest(1,begin+1000,begin+1000,[],payload))==accepted
    assert r.db.execute("SELECT count(*) FROM alerts").fetchone()[0]==1
    assert not r.db.execute("SELECT count(*) FROM signals").fetchone()[0]
    r.db.close()
    assert not mon.annotation(mon.tick(path,ledger,begin+2000))
    assert mon.tick(path,ledger,begin+240000)["alerts"][0]["minutes"]==1
    with pytest.raises(ValueError):
        mon.tick(path,ledger,begin)


def test_monitor_changes_and_health(store):
    from scripts import macro_monitor as mon
    db,root=store
    def poll(t):
        return mon.tick(root/"events.sqlite",root/"ledger",t)
    m.ingest(db,snap(root,ics(event()),T-5000000),lambda:T-5000000)
    assert poll(T-4999999)["health"]["bls"]=="OK"
    with db:
        db.execute("INSERT INTO failures(source,at_ms,error) VALUES('bls',?, 'timeout')",(T-4900000,))
    assert poll(T-4800000)["health"]["bls"]=="DEGRADED"
    for n in (60,30,15):
        assert poll(T-n*60000)["alerts"][-1]["minutes"]==n
    assert poll(T-899999)["health"]["bls"]=="STALE"
    for i,status in enumerate(("CONFIRMED","CANCELLED")):
        at=T-800000+i*10000
        m.ingest(db,snap(root,ics(event(stamp="20270108T093000",seq=i+1,status=status)),at),lambda:at)
        result=poll(at+1)
        assert result["alerts"][-1]["change"]==("cancelled" if i else "rescheduled")
        assert bool(result["upcoming"])==bool(1-i)
        mon.export(result,root)
        lines=(root/"NTL_macro.txt").read_text().splitlines()
        assert len(lines)==5 and lines[0]=="NTL27" and "bls=OK" in lines[2]
