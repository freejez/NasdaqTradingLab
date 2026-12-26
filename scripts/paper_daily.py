"""D.35 daily matched comparisons. No prospective calendar features."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","POLARS_MAX_THREADS"):
    os.environ.setdefault(name,"6")
from datetime import date,timedelta
from pathlib import Path
from collections import Counter
from dataclasses import asdict
import math
import uuid
import numpy as np
if __package__:
    from .paper_reserve import Scenario, Limits, Sizing, replay, attribution
else:
    from paper_reserve import Scenario, Limits, Sizing, replay, attribution

PLAN=Path("docs/plans/V1.2D.35_DAILY.md")
REG=Path("reports/regime_2025-12-01_2026-10-01_20261212T065903245955/features")
ARMS={"base":(1,0,None),"reserve":(1,3,None),"filtered":(1,3,3),"fixed":(.2,0,None)}
LIMITS=Limits(3,4.5)


def jump(ticks,start):
    prev=None
    changes=[]
    for t,b,a in ticks:
        if t<start-1000:
            continue
        if t>=start+5000:
            break
        if not 0<b<=a<float("inf") or (prev and t<prev[0]):
            raise ValueError("invalid tick")
        mid=(a+b)/2
        if t>=start:
            if not prev or t-prev[0]>1000:
                return None
            changes.append(abs(mid-prev[1]))
        prev=t,mid
    if changes and start+5000-prev[0]<=1000:
        return round(max(changes),8)
    return None


def paired(values):
    if not values:
        return dict(n=0)
    x=np.array(values,dtype=float)
    means=np.random.default_rng(35).choice(x,(5000,len(x))).mean(axis=1)
    return dict(n=len(x),mean=float(x.mean()),ci95=np.quantile(means,[.025,.975]).tolist()
                if len(x)>1 else None)


def ledger(ticks,signal,spec):
    result={}
    for arm,(lots,reserve,cap) in ARMS.items():
        cfg=Scenario(lots=lots)
        events=replay(ticks,[(signal,1)],spec,cfg,LIMITS,Sizing(reserve,cap))["events"]
        trades=attribution(events,cfg,spec,LIMITS)
        entry=next((e for e in events if e["event"]=="entry"),None)
        result[arm]=dict(events=events,lots=entry["lots"] if entry else 0,
            pnl=events[-1].get("eur",0),trade=trades[0] if trades else None)
    return result


def summarize(rows):
    live=[r["arms"] for r in rows if "arms" in r]
    stats={}
    for arm in ARMS:
        a=[r[arm] for r in live]
        losses=sorted([-x["pnl"] for x in a],reverse=True)
        stats[arm]=dict(states=dict(Counter(x["events"][-1]["event"] for x in a)),
            worst=max(losses,default=None),tail=float(np.mean(losses[:math.ceil(.05*len(a))])) if a else None,
            stop_overruns=sum(x["trade"]["stop_excess_fill"]>1e-8 for x in a if x["trade"]))
    matches=[r for r in live if r["reserve"]["lots"]==r["fixed"]["lots"]>0]
    by_event={}
    for announced in (True,False):
        subset=[r for r in rows if r.get("announced")==announced]
        pairs=[r for r in subset if r["jump"] is not None and r["control"] is not None]
        by_event[str(announced)]=dict(days=len(subset),control_events=sum(r["near_control"] for r in subset),
            delta=paired([r["jump"]-r["control"] for r in pairs]))
    regimes={}
    for k in sorted({r["regime"] for r in rows if "arms" in r}):
        sub=[r["arms"]["reserve"] for r in rows if "arms" in r and r["regime"]==k]
        regimes[k]=dict(days=len(sub),exits=sum(x["lots"]>0 for x in sub),
                        mean_eur=float(np.mean([x["pnl"] for x in sub])))
    return dict(days=len(live),arms=stats,regimes=regimes,jump_points=by_event,
        reserve_minus_base=paired([r["reserve"]["pnl"]-r["base"]["pnl"] for r in live]),
        equal_lots=paired([r["reserve"]["pnl"]-r["fixed"]["pnl"] for r in matches]))


def run():
    import build_causal_shocks as build
    import calendar_liquidity as cal
    from bridge_drill import specs
    pl=build.pl
    spec=specs(Path("data/metadata"))["NAS100.r"]
    events=set(cal.schedule().cluster_ms.tolist())
    out=Path("reports")/("daily_v12d35_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    rows=[]
    for i in range(92):
        day=date(2026,6,1)+timedelta(days=i)
        if day.weekday()>4:
            continue
        day=str(day)
        path=build.path_for(day)
        reg=REG/f"{day}.parquet"
        row=dict(day=day,path=str(path))
        rows.append(row)
        if not path.exists():
            row["error"]="missing partition"
            continue
        at=build.d.stamp(day)+45000000
        signal=at-5000
        ctrl=at-600000
        t=pl.col("time_msc")
        ticks=(pl.scan_parquet(path).select("time_msc","bid","ask")
               .filter(t.is_between(ctrl-1000,ctrl+5000)|t.is_between(signal-5000,at+90000)).collect().rows())
        row.update(sha=build.v.sha(path),signal_ms=signal,announced=at in events,
                   near_control=any(abs(x-ctrl)<=60000 for x in events),jump=jump(ticks,at),
                   control=jump(ticks,ctrl),regime="UNKNOWN")
        if reg.exists():
            f=(pl.scan_parquet(reg).select("available_ms","volatility_regime")
               .filter(pl.col("available_ms").is_between(signal-5000,signal-1))
               .sort("available_ms").collect())
            row["regime_sha"]=build.v.sha(reg)
            if len(f):
                row["available_ms"],row["regime"]=f.row(-1)
        try:
            row["arms"]=ledger([q for q in ticks if q[0]>=signal-5000],signal,spec)
        except ValueError as exc:
            if str(exc) not in ("invalid quote or discontinuity","decision before coverage","incomplete replay"):
                raise
            row["error"]=str(exc)
        build.d.atomic(out/f"{day}.json",row)
    result=summarize(rows)
    build.d.atomic(out/"report.json",dict(status="complete",plan=build.v.sha(PLAN),seed=35,
        calendar=build.v.sha(cal.prev.DATA/"schedule.csv"),regime_dir=str(REG),spec=spec,
        scenario=asdict(Scenario()),limits=asdict(LIMITS),arms=ARMS,rows=rows,summary=result))
    print(result,Counter(r.get("error") for r in rows))


if __name__=="__main__":
    run()
