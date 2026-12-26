"""D.29 read-only projection of D.25 deliveries and D.27 calendar."""
import argparse
import json
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path

if __package__:
    from . import macro_monitor as mon
else:
    import macro_monitor as mon


def liquidity(db, now):
    if db is None:
        return "offline", None, None
    row = db.execute("""
        SELECT stamp, missing, status, reason, forecast
        FROM delivery LEFT JOIN signals ON stamp=t
        WHERE arrival<=? AND stamp<=? ORDER BY stamp DESC LIMIT 1
    """, (now, now)).fetchone()
    if not row:
        return "waiting", None, None
    stamp, missing, status, reason, p = row
    if now-stamp >= 5000:
        return "stale", stamp, None
    if missing or status != "ready":
        return "missing" if missing else "rebuilding", stamp, None
    if reason != "ready" or not isinstance(p, (float, int)) or not 0 <= p <= 1:
        return "no_score", stamp, None
    return "ready", stamp, p


def publish(folder, macro, risk, symbol):
    if symbol not in ("NAS100.r", "NAS100", "NONE") or (symbol=="NONE" and risk[2] is not None):
        raise ValueError("unbound forecast")
    state, stamp, p = risk
    event = macro["upcoming"]
    fields = [f"NTL29|{symbol}", str(macro["at"]), state, str(stamp or 0),
              "-" if p is None else f"{100*p:.2f}%",
              str(event["scheduled_ms"] if event else 0),
              event["title"] if event else "Aucun horaire connu sur 24 h",
              " ".join(f"{k}={v}" for k,v in macro["health"].items()),
              ", ".join(a["source"]+" "+a["change"] for a in macro["alerts"]) or "-"]
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder/(uuid.uuid4().hex+".tmp")
    try:
        tmp.write_bytes("".join((" ".join(f.split())[:300] or "-")+"\r\n" for f in fields).encode())
        for attempt in range(6):
            try:
                tmp.replace(folder/"NTL_dashboard.txt")
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.01 * 2**attempt)
    finally:
        tmp.unlink(missing_ok=True)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("data/shadow"))
    parser.add_argument("--receiver", type=Path)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--frames", type=int, help="Record 1 to 300 consecutive publications")
    parser.add_argument("--receiver-symbol", choices=["NAS100.r", "NAS100"])
    args = parser.parse_args()
    if args.frames is not None and (args.watch or not 1 <= args.frames <= 300):
        parser.error("--frames requires 1..300 and excludes --watch")
    if bool(args.receiver) != bool(args.receiver_symbol):
        parser.error("--receiver and --receiver-symbol must be paired")
    root = Path("reports")/("dashboard_v12d31_"+uuid.uuid4().hex)
    root.mkdir()
    print(root, flush=True)
    last = None
    count = 0
    with (root/"observations.jsonl").open("x", encoding="utf8") as log, (root/"frames.jsonl").open("x") as frames:
        while True:
            started = time.monotonic()
            now = mon.archive.now_ms()
            try:
                macro = mon.tick(mon.archive.DB, Path("data/dashboard_macro.sqlite"), now)
            except sqlite3.Error:
                macro = dict(at=now, upcoming=None, health={"archive":"ERROR"}, alerts=[])
            risk = liquidity(None, now)
            if args.receiver:
                try:
                    with closing(sqlite3.connect(args.receiver.resolve().as_uri()+"?mode=ro", uri=True)) as db:
                        risk = liquidity(db, now)
                except sqlite3.Error:
                    risk = ("error", None, None)
            before = time.perf_counter_ns()
            publish(args.folder, macro, risk, args.receiver_symbol or "NONE")
            elapsed = (time.perf_counter_ns()-before)//1000
            count += 1
            if args.frames:
                frames.write(json.dumps(dict(seq=count, frame_ms=now, publish_us=elapsed,
                                             symbol=args.receiver_symbol or "NONE"))+"\n")
                frames.flush()
            key = (risk, macro["health"], macro["upcoming"])
            if key != last or macro["alerts"]:
                log.write(json.dumps(dict(**macro, symbol=args.receiver_symbol, risk=risk, decision="OBSERVE_ONLY"))+"\n")
                log.flush()
                last = key
            if not args.watch and count >= (args.frames or 1):
                break
            time.sleep(max(0.05, 1.0 - (time.monotonic() - started)))
    if args.frames:
        temp = root/"complete.tmp"
        temp.write_text(json.dumps(dict(frames=count)))
        temp.replace(root/"complete.json")


if __name__ == "__main__":
    run()
