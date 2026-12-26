"""D.29 deterministic polling simulation. No MT5 connection."""
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import sqlite3
import uuid

if __package__:
    from .shadow_dashboard import liquidity
else:
    from shadow_dashboard import liquidity


def display(now, at, risk, source, chart):
    # MQL TimeGMT has whole-second precision.
    clock = now // 1000 * 1000
    if at is None or not -999 <= clock-at < 10000:
        return "offline", None
    state, stamp, p = risk
    if (source != chart or chart not in ("NAS100.r","NAS100") or state != "ready"
            or stamp is None or not 0 < stamp <= at or clock-stamp >= 5000 or p is None):
        return "connected", None
    return "connected", stamp


def simulate(arrivals, states, period, writer, reader):
    start = arrivals[0]
    seen = set()
    obsolete = set()
    for now in range(start+reader, arrivals[-1]+10000, 1000):
        at = now - (now-start-writer) % period
        if at < start+writer:
            continue
        i = bisect_right(arrivals, at)-1
        j = bisect_right(arrivals, now)-1
        _, stamp = display(now, at, states[i], "NAS100.r", "NAS100.r")
        if stamp is not None:
            seen.add(stamp)
            if states[j][1] != stamp:
                obsolete.add(stamp)
    return len(seen), len(obsolete)


def run():
    from dashboard_replay import source
    wal = Path(str(source)+"-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("uncheckpointed archive")
    db = sqlite3.connect(source.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
    try:
        arrivals = [r[0] for r in db.execute("SELECT DISTINCT arrival FROM delivery ORDER BY arrival")]
        if not 1788220800000 <= arrivals[0] <= arrivals[-1] < 1788307200000:
            raise ValueError("outside September 1")
        states = [liquidity(db,t) for t in arrivals]
        total = db.execute("SELECT count(*) FROM signals WHERE forecast IS NOT NULL").fetchone()[0]
    finally:
        db.close()
    report = dict(source=str(source), forecasts=total, available=sum(s[0]=="ready" for s in states),
                  phase_step_ms=100, reader_ms=1000, simulations={})
    for period in (2000,1000,500):
        rows = [simulate(arrivals, states, period, w, r)
                for w in range(0,period,100) for r in range(0,1000,100)]
        report["simulations"][period] = dict(phases=len(rows),
            seen=dict(Counter(n for n,_ in rows)), superseded=dict(Counter(n for _,n in rows)))
    root = Path("reports")/("cadence_v12d29_"+uuid.uuid4().hex)
    root.mkdir()
    temp = root/"status.tmp"
    temp.write_text(json.dumps(report,indent=2))
    temp.replace(root/"status.json")
    print(root,report)


if __name__=="__main__":
    run()
