"""D.27 observational heartbeat. One durable ledger per archive and consumer."""
import argparse
import json
import sqlite3
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from . import macro_archive as archive
else:
    import macro_archive as archive


def state(h):
    if h["age_ms"] is None:
        return "NEVER"
    if h["age_ms"] >= 3600000:
        return "STALE"
    if (h["last_failure_ms"] or -1) >= h["last_success_ms"]:
        return "DEGRADED"
    return "OK"


def tick(path, ledger, at):
    """Retry the same timestamp to recover the exact Shadow annotation."""
    with closing(sqlite3.connect(ledger)) as out, out:
        out.execute("BEGIN IMMEDIATE")
        out.execute("CREATE TABLE IF NOT EXISTS ticks(at INTEGER PRIMARY KEY,path TEXT,payload TEXT)")
        out.execute("CREATE TABLE IF NOT EXISTS sent(k TEXT PRIMARY KEY)")
        last = out.execute("SELECT * FROM ticks ORDER BY at DESC LIMIT 1").fetchone()
        key = str(path.resolve())
        if last and (last[1] != key or last[0] > at):
            raise ValueError("archive mismatch or clock regression")
        if last and last[0] == at:
            return json.loads(last[2])
        previous = json.loads(last[2]) if last else {}
        alerts = []
        with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            view = archive.observe(db, at)
            health = {s: state(h) for s,h in view["health"].items()}
            for source, status in health.items():
                if previous.get("health", {}).get(source) != status:
                    alerts.append(dict(source=source, change=status))
            cursor = previous.get("cursor", 0)
            rows = db.execute("""SELECT r.*,s.indexed_ms FROM revisions r
                JOIN snapshots s ON s.id=r.snapshot
                WHERE r.id>? AND s.indexed_ms<? ORDER BY r.id""", (cursor, at))
            for r in rows:
                cursor = r["id"]
                if not last and at-r["indexed_ms"] > 3600000:
                    continue
                if r["change"] != "new" or r["scheduled_ms"] is None or r["scheduled_ms"] <= at:
                    alerts.append(dict(source=r["source"], uid=r["uid"], change=r["change"],
                                       scheduled_ms=r["scheduled_ms"], revision=cursor,
                                       title=json.loads(r["details"])["title"]))
        upcoming = [e for e in view["events"] if e["scheduled_ms"] is not None]
        for e in upcoming:
            delta = e["scheduled_ms"] - at
            if not 0 < delta <= 3600000:
                continue
            lead = next(n for n in (1,5,15,30,60) if delta <= n*60000)
            for s in e["sources"]:
                identity = json.dumps([s["source"], s["uid"], e["scheduled_ms"], lead])
                if out.execute("INSERT OR IGNORE INTO sent VALUES(?)", (identity,)).rowcount:
                    alerts.append(dict(source=s["source"], uid=s["uid"], change="due",
                                       minutes=lead, scheduled_ms=e["scheduled_ms"], title=e["title"]))
        result = dict(at=at, health=health, cursor=cursor, alerts=alerts,
                      upcoming=upcoming[0] if upcoming else None, training_enabled=False)
        out.execute("INSERT INTO ticks VALUES(?,?,?)", (at,key,json.dumps(result)))
        return result


def annotation(result):
    return json.dumps(result["alerts"], sort_keys=True) if result["alerts"] else None


def export(result, folder):
    folder.mkdir(parents=True, exist_ok=True)
    health = " ".join(f"{k}={v}" for k,v in result["health"].items())
    event = result["upcoming"]
    upcoming = "Aucun horaire connu sur 24 h"
    if event:
        utc = datetime.fromtimestamp(event["scheduled_ms"]/1000, timezone.utc)
        upcoming = f"{utc:%Y-%m-%d %H:%M} UTC {event['title']}"
    changes = ", ".join(a["source"]+" "+a["change"]+
                        (f" <= {a['minutes']} min" if "minutes" in a else "")
                        for a in result["alerts"])
    lines = ["NTL27",str(result["at"]//1000),health,upcoming,changes or "Aucune nouvelle alerte"]
    temp = folder / (uuid.uuid4().hex+".tmp")
    try:
        temp.write_bytes("".join(" ".join(line.split())[:400]+"\r\n" for line in lines).encode())
        temp.replace(folder/"NTL_macro.txt")
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("data/shadow"))
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        result = tick(archive.DB, Path("data/macro_monitor.sqlite"), archive.now_ms())
        export(result, args.folder)
        print(json.dumps(result), flush=True)
        if not args.watch:
            break
        time.sleep(30)
