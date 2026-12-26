"""D.34 paired execution scenarios. See docs/plans/V1.2D.34_RESERVE.md."""
import os
for key in ("POLARS_MAX_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ.setdefault(key,"6")
import json
import uuid
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path

if __package__:
    from .paper_ledger import Scenario, Limits, Sizing, replay
else:
    from paper_ledger import Scenario, Limits, Sizing, replay


def attribution(events,cfg,spec,limits):
    balance=cfg.starting_eur
    rows=[]
    for e in events:
        if e["event"]=="entry":
            lots=e.get("lots",cfg.lots)
        elif e["event"]=="trigger":
            mark=e["points"]*lots*spec["trade_contract_size"]*cfg.eur_per_usd
            trigger=e
        elif e["event"]=="exit":
            stop=cfg.stop_points*lots*spec["trade_contract_size"]*cfg.eur_per_usd
            floor=cfg.starting_eur-limits.daily_eur
            rows.append(dict(lots=lots,reason=e["reason"],delay_ms=e["at"]-trigger["at"],
                stop_excess_trigger=max(0,-mark-stop),stop_excess_fill=max(0,-e["eur"]-stop),
                latency_loss=mark-e["eur"],daily_excess_trigger=max(0,floor-balance-mark),
                daily_excess_fill=max(0,floor-e["balance_eur"])))
            balance=e["balance_eur"]
    return rows


def summary(rows):
    trades=[t for r in rows for t in r["trades"]]
    return dict(runs=len(rows),exits=len(trades),lots=round(sum(t["lots"] for t in trades),4),
        rejected=dict(Counter(e["event"] for r in rows for e in r["events"]
                              if e["event"].endswith(("_reject","_halt")))),
        daily_breaches=sum(t["daily_excess_fill"]>1e-8 for t in trades),
        stop_overruns=sum(t["stop_excess_fill"]>1e-8 for t in trades),
        worse_after_trigger=sum(t["latency_loss"]>1e-8 for t in trades))


def run():
    import build_causal_shocks as build
    from bridge_drill import specs
    spec=specs(Path("data/metadata"))["NAS100.r"]
    prior=Path("reports/paper_stress_v12d33_ba2874f95d1f4843888ea1351f4b7023/report.json")
    old=json.loads(prior.read_text())
    breaches=[t for r in old["runs"] if r["guarded"]
              for t in attribution(r["events"],Scenario(**r["scenario"]),old["contract"],Limits(**old["limits"]))
              if t["daily_excess_fill"]>1e-8]
    limits=Limits(3,4.5)
    inputs={}
    rows=[]
    for n in (2,3,4,8,9):
        day=f"2026-09-{n:02d}"
        path=build.path_for(day)
        start=build.d.stamp(day)+49500000
        decisions=[(start,1),(start+120000,-1)]
        ticks=(build.pl.scan_parquet(path).select("time_msc","bid","ask")
               .filter(build.pl.col("time_msc").is_between(start-10000,start+300000)).collect())
        inputs[day]=dict(path=str(path),sha=build.v.sha(path),ticks=len(ticks),decisions=decisions)
        for extra in (0,1,3):
            quotes=[(t,b,round(a+extra,2)) for t,b,a in ticks.iter_rows()]
            for latency,slip in product((50,100,200,500,1000),(.1,.25,1.)):
                cfg=Scenario(lots=1,latency_ms=latency,slip_points=slip)
                for reserve,cap in product((0,3),(None,3)):
                    policy=Sizing(reserve,cap)
                    result=replay(quotes,decisions,spec,cfg,limits,policy)
                    trades=attribution(result["events"],cfg,spec,limits)
                    rows.append(dict(day=day,extra=extra,cfg=asdict(cfg),policy=asdict(policy),
                        arm=f"reserve{reserve}_cap{cap}",trades=trades,**result))
    totals={key:summary([r for r in rows if r["arm"]==key]) for key in sorted({r["arm"] for r in rows})}
    out=Path("reports")/("reserve_v12d34_"+uuid.uuid4().hex)
    out.mkdir()
    build.d.atomic(out/"report.json",dict(status="complete",inputs=inputs,contract=spec,
        limits=asdict(limits),prior=str(prior),breaches=breaches,totals=totals,rows=rows))
    print(out,len(breaches),sum(t["daily_excess_trigger"]>1e-8 for t in breaches),totals)


if __name__=="__main__":
    run()
