"""D.30 bounded local bridge drill, no terminal or market data access."""
import argparse
import json
import math
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from .dashboard_cadence import display
    from .shadow_dashboard import mon, publish
else:
    from dashboard_cadence import display
    from shadow_dashboard import mon, publish

FIELDS = """digits point trade_tick_size trade_contract_size volume_min volume_max
volume_step volume_limit trade_stops_level trade_freeze_level currency_profit
currency_margin trade_calc_mode trade_exemode filling_mode margin_initial margin_maintenance""".split()


def specs(folder):
    result = {}
    for symbol, prefix in (("NAS100","demo"), ("NAS100.r","live")):
        path = folder / f"{prefix}_{symbol}_inspection.json"
        info = json.loads(path.read_text(encoding="utf-8-sig"))["symbol"]
        if info["name"] != symbol:
            raise ValueError("symbol mismatch")
        result[symbol] = {k: info[k] for k in FIELDS}
    return result


def stats(values):
    x = sorted(values)
    return dict(n=len(x), p50=x[(len(x)-1)//2], p95=x[math.ceil(.95*len(x))-1], maximum=x[-1])


def read(folder):
    lines = (folder/"NTL_dashboard.txt").read_text(encoding="utf8").splitlines()
    now = mon.archive.now_ms()
    if len(lines)!=9 or lines[0]!="NTL29|NONE" or lines[2:5]!=["offline","0","-"]:
        raise ValueError("unexpected frame")
    at = int(lines[1])
    status, _ = display(now, at, ("offline",None,None), "NONE","NAS100")
    return dict(at=at, age_ms=now-at, status=status)


def drill(seconds):
    if seconds < 25:
        raise ValueError("need at least 25 seconds")
    root = Path("reports")/("bridge_v12d30_"+uuid.uuid4().hex)
    root.mkdir()
    print(root, flush=True)
    symbols = specs(Path("data/metadata"))
    start = time.perf_counter()+0.1
    pause = seconds//3
    writes = []
    def wait(t):
        time.sleep(max(0,start+t-time.perf_counter()))
        return (time.perf_counter()-start-t)*1000

    def reader():
        rows = []
        for i in range(seconds):
            late = wait(i+.25)
            rows.append(dict(i=i, late_ms=late, **read(root)))
        return rows

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(reader)
        for i in range(seconds):
            if pause <= i < pause+12:
                continue
            late = wait(i)
            at = mon.archive.now_ms()
            macro = mon.tick(mon.archive.DB, root/"monitor.sqlite", at)
            before = time.perf_counter()
            publish(root, macro, ("offline",None,None), "NONE")
            writes.append(dict(i=i, at=at, late_ms=late, publish_ms=(time.perf_counter()-before)*1000))
        reads = future.result()
    stale = [r["i"] for r in reads if r["status"]=="offline"]
    ok = (bool(stale) and min(stale)>=pause and max(stale)<pause+12
          and reads[pause+12]["at"]==writes[pause]["at"]
          and all(r["at"]==w["at"] for r,w in zip(
              [r for r in reads if not pause<=r["i"]<pause+12],writes,strict=True)))
    summary = dict(ok=ok, seconds=seconds, pause=pause, stale=stale,
        jitter_ms=stats([r["late_ms"] for r in reads]),
        writer_late_ms=stats([r["late_ms"] for r in writes]),
        publish_ms=stats([r["publish_ms"] for r in writes]),
        age_ms=stats([r["age_ms"] for r in reads if not pause<=r["i"]<pause+12]),
        differences=[k for k in FIELDS if symbols["NAS100"][k]!=symbols["NAS100.r"][k]])
    tmp = root/"report.tmp"
    tmp.write_text(json.dumps(dict(summary=summary,symbols=symbols,writes=writes,reads=reads),indent=2))
    tmp.replace(root/"report.json")
    print(summary)
    if not ok:
        raise RuntimeError("bridge timing or recovery failure")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds",type=int,default=60)
    drill(parser.parse_args().seconds)
