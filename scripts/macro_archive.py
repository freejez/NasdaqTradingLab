"""D.26 prospective snapshot index. No market data or model dependencies."""
import argparse,hashlib,json,sqlite3,sys,time,uuid
from datetime import datetime
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import archive_macro_sources as feeds
from macro_formats import parse,millis,UTC

ROOT=Path("data/macro_snapshots")
DB=Path("data/macro_calendar.sqlite")


def now_ms():
    return time.time_ns()//1000000


def connect(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(path)
    db.row_factory=sqlite3.Row
    db.executescript("""
    PRAGMA foreign_keys=ON;
    PRAGMA journal_mode=WAL;
    PRAGMA synchronous=FULL;
    CREATE TABLE IF NOT EXISTS snapshots(
      id INTEGER PRIMARY KEY, source TEXT NOT NULL, received_ms INTEGER NOT NULL,
      indexed_ms INTEGER NOT NULL, sha TEXT NOT NULL, folder TEXT NOT NULL UNIQUE,
      url TEXT NOT NULL, items INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS revisions(
      id INTEGER PRIMARY KEY, snapshot INTEGER REFERENCES snapshots(id),
      source TEXT,uid TEXT,scheduled_ms INTEGER,published_ms INTEGER,status TEXT,
      change TEXT,details TEXT,UNIQUE(snapshot,source,uid));
    CREATE INDEX IF NOT EXISTS by_uid ON revisions(source,uid,id);
    CREATE TABLE IF NOT EXISTS failures(id INTEGER PRIMARY KEY,source TEXT,at_ms INTEGER,error TEXT);
    """)
    return db


def ingest(db,folder,clock=None,*,allow_fixture=False):
    folder=Path(folder).resolve()
    if (folder/'fixture_only.json').exists() and not allow_fixture:
        raise ValueError('fixture excluded from prospective archive')
    name=folder.parent.name
    meta=json.loads((folder/"metadata.json").read_text(encoding="utf-8"))
    if (name not in feeds.FEEDS or meta["url"]!=feeds.FEEDS[name] or
            meta["file"]!=feeds.filename(name) or meta["training_enabled"] is not False):
        raise ValueError("metadata mismatch")
    received=millis(datetime.fromisoformat(meta["received_utc"]))
    payload=(folder/meta["file"]).read_bytes()
    if len(payload)>5000000 or hashlib.sha256(payload).hexdigest()!=meta["sha256"]:
        raise ValueError("snapshot hash or size")
    calendar=name in feeds.CALENDARS
    items=parse(payload,calendar)
    with db:
        db.execute("BEGIN IMMEDIATE")
        seen=db.execute("SELECT sha,received_ms FROM snapshots WHERE folder=?",(str(folder),)).fetchone()
        if seen:
            if tuple(seen)!=(meta["sha256"],received):
                raise ValueError("changed metadata")
            return []
        last=db.execute("SELECT max(received_ms) FROM snapshots WHERE source=?",(name,)).fetchone()[0]
        if last is not None and received<last:
            raise ValueError("out-of-order receipt")
        previous={r["uid"]:json.loads(r["details"]) for r in db.execute("""
            SELECT uid,details FROM revisions WHERE id IN
            (SELECT max(id) FROM revisions WHERE source=? GROUP BY uid)""",(name,))}
        count=len(items)
        if calendar:
            for uid,old in previous.items():
                if uid not in items and old["scheduled"]>=received and old["status"] not in ("CANCELLED","UNLISTED"):
                    items[uid]=dict(old,status="UNLISTED")
        snapshot=db.execute("""INSERT INTO snapshots(source,received_ms,indexed_ms,sha,folder,url,items)
            VALUES(?,?,?,?,?,?,?)""",(name,received,0,meta["sha256"],str(folder),meta["url"],count)).lastrowid
        alerts=[]
        for uid,event in items.items():
            old=previous.get(uid)
            if old==event:
                continue
            if old and event["sequence"]<old["sequence"]:
                raise ValueError("sequence regression")
            change="new"
            if old:
                change="updated"
                if old["scheduled"]!=event["scheduled"]:
                    change="rescheduled"
                if old["status"]!=event["status"]:
                    change="status"
            if event["status"] in ("CANCELLED","UNLISTED"):
                change=event["status"].lower()
            db.execute("""INSERT INTO revisions(snapshot,source,uid,scheduled_ms,published_ms,status,change,details)
              VALUES(?,?,?,?,?,?,?,?)""",(snapshot,name,uid,event["scheduled"],event["published"],
                event["status"],change,json.dumps(event,ensure_ascii=False,sort_keys=True)))
            alerts.append(dict(source=name,uid=uid,change=change,old_ms=old and old["scheduled"],
                               scheduled_ms=event["scheduled"],title=event["title"]))
        indexed=(clock or now_ms)()
        prior=db.execute("SELECT max(indexed_ms) FROM snapshots WHERE id<>?",(snapshot,)).fetchone()[0]
        if indexed<max(received,prior or 0):
            raise ValueError("clock regression or future receipt")
        db.execute("UPDATE snapshots SET indexed_ms=? WHERE id=?",(indexed,snapshot))
    return alerts


def observe(db,at,horizon=86400000):
    """As-of view. A snapshot is visible strictly after local indexing."""
    rows=db.execute("""SELECT r.*,s.received_ms,s.indexed_ms FROM revisions r JOIN snapshots s ON s.id=r.snapshot
        WHERE r.id IN (SELECT max(x.id) FROM revisions x JOIN snapshots y ON y.id=x.snapshot
        WHERE y.indexed_ms<? GROUP BY x.source,x.uid) ORDER BY r.id""",(at,))
    grouped={}
    for row in rows:
        event=json.loads(row["details"])
        scheduled=event["scheduled"]
        if event["status"] in ("CANCELLED","UNLISTED"):
            continue
        if scheduled is not None:
            if not at<=scheduled<=at+horizon:
                continue
        elif not at-horizon<=event["published"]<=at:
            continue
        key=(event["title"].casefold(),scheduled,event["published"])
        item=grouped.setdefault(key,dict(title=event["title"],scheduled_ms=scheduled,
            published_ms=event["published"],sources=[]))
        item["sources"].append({k:row[k] for k in ("source","uid","received_ms","indexed_ms","status")})
    health={}
    for name in feeds.FEEDS:
        row=db.execute("""SELECT received_ms,indexed_ms FROM snapshots WHERE source=? AND indexed_ms<?
             ORDER BY id DESC LIMIT 1""",(name,at)).fetchone()
        err=db.execute("SELECT max(at_ms) FROM failures WHERE source=? AND at_ms<?",(name,at)).fetchone()[0]
        health[name]=dict(last_success_ms=row and row["received_ms"],last_failure_ms=err,
            age_ms=at-row["received_ms"] if row else None)
    return dict(as_of_ms=at,training_enabled=False,health=health,events=sorted(grouped.values(),
        key=lambda e:e["scheduled_ms"] if e["scheduled_ms"] is not None else e["published_ms"]))


def shadow(path,at,horizon=86400000):
    db=sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
    db.row_factory=sqlite3.Row
    try:
        db.execute("BEGIN")
        return observe(db,at,horizon)
    finally:
        db.close()


def shadow_alert(path,at,lead_ms=900000):
    """Optional D.25 text annotation, evaluated as of a heartbeat, no feature output."""
    view=shadow(path,at,lead_ms)
    upcoming=[e for e in view["events"] if e["scheduled_ms"] is not None]
    if not upcoming:
        return None
    return json.dumps(dict(as_of_ms=at,events=upcoming,health=view["health"]),sort_keys=True)


def sync(db,root,names,fetch=True):
    results=[]
    def failed(name,exc,folder=None):
        with db:
            db.execute("INSERT INTO failures(source,at_ms,error) VALUES(?,?,?)",(name,now_ms(),str(exc)))
        results.append(dict(source=name,error=str(exc),folder=str(folder) if folder else None))

    for name in names:
        try:
            folders=[feeds.collect(name,root)] if fetch else sorted(p.parent for p in (root/name).glob("*/metadata.json"))
        except Exception as exc:
            failed(name,exc)
            continue
        if not folders:
            results.append(dict(source=name,empty=True))
        for folder in folders:
            try:
                alerts=ingest(db,folder)
                results.append(dict(source=name,folder=str(folder),alerts=alerts))
            except Exception as exc:
                failed(name,exc,folder)
    return results


def atomic(path,value):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
    temp.replace(path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["collect","index","view"])
    p.add_argument("--sources",nargs="+",choices=list(feeds.FEEDS),default=list(feeds.FEEDS))
    p.add_argument("--db",type=Path,default=DB)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--cycles",type=int,default=1)
    p.add_argument("--interval",type=int,default=3600)
    p.add_argument("--as-of")
    p.add_argument("--hours",type=int,default=24)
    args=p.parse_args()
    if args.hours<=0 or args.cycles<1 or args.interval<60 or (args.action!="collect" and args.cycles!=1):
        p.error("invalid horizon or polling parameters")
    if args.action=="view":
        at=millis(datetime.fromisoformat(args.as_of)) if args.as_of else now_ms()
        print(json.dumps(shadow(args.db,at,args.hours*3600000),indent=2))
        return
    out=Path("reports")/("macro_v12d26_"+uuid.uuid4().hex)
    out.mkdir(parents=True)
    print(out,flush=True)
    atomic(out/"config.json",dict(action=args.action,sources={k:feeds.FEEDS[k] for k in args.sources},
        db=str(args.db),root=str(args.root),cycles=args.cycles,interval=args.interval,training_enabled=False,
        scripts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 [Path(__file__),Path(feeds.__file__),Path(__file__).with_name("macro_formats.py")]}))
    db=connect(args.db)
    failures=0
    start=time.monotonic()
    try:
        for i in range(args.cycles):
            if i:
                time.sleep(args.interval)
            result=sync(db,args.root,args.sources,args.action=="collect")
            atomic(out/f"cycle_{i:04}.json",result)
            failures+=sum("error" in row for row in result)
            print("cycle",i+1,"errors",failures,flush=True)
        atomic(out/"status.json",dict(success=not failures,failures=failures,elapsed=time.monotonic()-start))
    finally:
        db.close()
    if failures:
        raise SystemExit(1)


if __name__=="__main__":
    main()
