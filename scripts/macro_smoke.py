"""D.26 isolated manual-field smoke. No downloaded payloads or production imports."""
import sys,uuid,hashlib
from pathlib import Path
from datetime import datetime
sys.path.insert(0,str(Path(__file__).resolve().parent))
import macro_archive as m
from macro_formats import UTC,millis

BLS="https://www.bls.gov/schedule/2027/01_sched.htm"
BEA=m.feeds.FEEDS["bea"]


def fixture(rows):
    return ("BEGIN:VCALENDAR\r\nVERSION:2.0\r\n"+"".join(
        f"BEGIN:VEVENT\r\nUID:{uid}\r\nSUMMARY:{title}\r\nDTSTART{stamp}\r\nSEQUENCE:0\r\nEND:VEVENT\r\n"
        for uid,title,stamp in rows)+"END:VCALENDAR\r\n").encode()


def main():
    out=Path("reports")/("macro_smoke_v12d26_"+uuid.uuid4().hex)
    out.mkdir(parents=True)
    print(out,flush=True)
    m.atomic(out/"config.json",dict(kind="manual fields in reconstructed fixtures only",
        sources=[BLS,BEA],live_capture=False,training_enabled=False,
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    base=out/"fixtures"
    db=m.connect(out/"fixture.sqlite")
    events={
        "bea":[("60c2963e-adbe-4467-b7b3-c55ddedcead4","U.S. International Trade in Goods and Services\\, November 2026",":20270107T133000Z")],
        "bls":[("fixture-payroll","Employment Situation",";TZID=America/New_York:20270108T083000"),
               ("fixture-cpi","Consumer Price Index",";TZID=America/New_York:20270113T083000")]}
    for name,rows in events.items():
        path=m.feeds.archive(name,fixture(rows),datetime.now(UTC),base)
        m.atomic(path/"fixture_only.json",dict(downloaded=False,source=BLS if name=="bls" else BEA))
        assert len(m.ingest(db,path,allow_fixture=True))==len(rows)
        assert not m.ingest(db,path,allow_fixture=True)
    at=millis(datetime(2027,1,7,13,20,tzinfo=UTC))
    view=m.shadow(out/"fixture.sqlite",at,7*86400000)
    assert [e["scheduled_ms"] for e in view["events"]]==[
        millis(datetime(2027,1,day,13,30,tzinfo=UTC)) for day in (7,8,13)]
    assert m.shadow_alert(out/"fixture.sqlite",at) is not None
    m.atomic(out/"manual_view.json",view)
    db.close()

    synthetic=out/"synthetic"
    path=synthetic/"revisions.sqlite"
    db=m.connect(path)
    changes=[]
    for i,stamp in enumerate(["083000","083000","100000"]):
        data=fixture([("demo","Synthetic release",";TZID=America/New_York:20270107T"+stamp)])
        receipt=datetime(2027,1,6,12,i,tzinfo=UTC)
        folder=m.feeds.archive("bls",data,receipt,synthetic)
        m.atomic(folder/"fixture_only.json",dict(downloaded=False,synthetic=True))
        changes.extend(m.ingest(db,folder,lambda:millis(receipt)+1000,allow_fixture=True))
    assert [c["change"] for c in changes]==["new","rescheduled"]
    assert m.shadow(path,millis(receipt),48*3600000)["events"][0]["scheduled_ms"]==changes[-1]["old_ms"]
    assert m.shadow(path,millis(receipt)+1001,48*3600000)["events"][0]["scheduled_ms"]==changes[-1]["scheduled_ms"]
    assert db.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
    db.close()
    m.atomic(synthetic/"changes.json",changes)
    m.atomic(out/"complete.json",dict(manual_events=3,live_captures=0,synthetic_snapshots=3,synthetic_revisions=2))


if __name__=="__main__":
    main()

