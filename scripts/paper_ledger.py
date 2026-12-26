"""D.32 single-position paper ledger. No broker or forecast interface."""
from dataclasses import dataclass, asdict
from math import isfinite, isclose, floor


@dataclass(frozen=True)
class Scenario:
    starting_eur: float = 10000
    eur_per_usd: float = 0.90
    margin_fraction: float = 0.05
    lots: float = 0.1
    latency_ms: int = 200
    slip_points: float = 0.25
    commission_points: float = 0.5
    stop_points: float = 10
    target_points: float = 10
    horizon_ms: int = 60000


@dataclass(frozen=True)
class Limits:
    position_eur: float
    daily_eur: float


@dataclass(frozen=True)
class Sizing:
    reserve: float
    spread_cap: float | None
    fraction: float = .0003


def size_order(balance, bid, ask, spec, cfg, limits, policy):
    spread=round(ask-bid,10)
    if policy.spread_cap is not None and spread>policy.spread_cap:
        return 0., "spread_reject"
    fx=spec["trade_contract_size"]*cfg.eur_per_usd
    cost=spread+2*cfg.slip_points+cfg.commission_points
    risk=(max(cost,cfg.stop_points)+policy.reserve)*fx
    funds=((ask+cfg.slip_points)*cfg.margin_fraction+cost)*fx
    budget=min(limits.position_eur,policy.fraction*balance,
               limits.daily_eur+(balance-cfg.starting_eur))
    cap=min(cfg.lots,spec["volume_max"],budget/risk,balance/funds)
    if spec.get("volume_limit",0)>0:
        cap=min(cap,spec["volume_limit"])
    step=spec["volume_step"]
    lots=round(floor(cap/step+1e-10)*step,10)
    return (lots,"sized") if lots>=spec["volume_min"] else (0.,"size_reject")


def replay(ticks, decisions, spec, cfg=Scenario(), limits=None, sizing=None):
    """Decisions are pre-scheduled UTC milliseconds, never derived from outcomes."""
    if (not all(isfinite(x) and x>0 for x in asdict(cfg).values())
            or not 0<spec["volume_step"] or not 0<spec["volume_min"] <= cfg.lots <= spec["volume_max"]
            or not isclose(cfg.lots/spec["volume_step"],round(cfg.lots/spec["volume_step"]),abs_tol=1e-8)
            or spec["currency_profit"]!="USD" or cfg.margin_fraction>1
            or spec["trade_contract_size"]<=0):
        raise ValueError("invalid scenario or contract")
    if limits and not all(isfinite(x) and x>0 for x in asdict(limits).values()):
        raise ValueError("invalid risk limits")
    if sizing and (not limits or not 0<sizing.fraction<=1
                   or not 0<=sizing.reserve<float("inf")
                   or (sizing.spread_cap is not None and not 0<sizing.spread_cap<float("inf"))):
        raise ValueError("invalid sizing policy")
    schedule = list(decisions)
    if any(side not in (-1,1) for _,side in schedule) or any(
            x[0]>=y[0] for x,y in zip(schedule,schedule[1:])):
        raise ValueError("invalid schedule")
    units = spec["trade_contract_size"]*cfg.lots
    balance = peak = cfg.starting_eur
    dd = 0.
    log = []
    idx = 0
    prev = pending = position = trigger = None
    halted = False
    for t,bid,ask in ticks:
        if limits and prev is not None and t//86400000 != prev//86400000:
            raise ValueError("limited replay requires one UTC day")
        if not 0<bid<=ask<float("inf") or (prev is not None and (t<prev or t-prev>30000)):
            raise ValueError("invalid quote or discontinuity")
        while idx<len(schedule) and schedule[idx][0]<=t:
            at,side = schedule[idx]
            if prev is None and at<t:
                raise ValueError("decision before coverage")
            idx+=1
            busy = pending is not None or position is not None
            log.append(dict(at=at,side=side,event="daily_halt" if halted else "busy" if busy else "signal"))
            if not busy and not halted:
                if sizing:
                    if prev is None or at-prev>1000:
                        log.append(dict(at=at,event="stale_reject"))
                        continue
                    lots,event=size_order(balance,last_bid,last_ask,spec,cfg,limits,sizing)
                    log.append(dict(at=at,event=event,lots=lots,quote_ms=prev))
                    if not lots:
                        continue
                    units=spec["trade_contract_size"]*lots
                pending = at,side
        prev=t
        last_bid,last_ask=bid,ask
        if pending and t>=pending[0]+cfg.latency_ms:
            at,side=pending
            pending=None
            fill=(ask if side==1 else bid)+side*cfg.slip_points
            margin=fill*units*cfg.margin_fraction*cfg.eur_per_usd
            cost=(ask-bid+2*cfg.slip_points+cfg.commission_points)*units*cfg.eur_per_usd
            if limits:
                # The stop already uses net points, including spread and costs.
                planned=max(cost,cfg.stop_points*units*cfg.eur_per_usd)
                remaining=limits.daily_eur+(balance-cfg.starting_eur)
                if planned>min(limits.position_eur,remaining)+1e-10:
                    reason="position_reject" if planned>limits.position_eur+1e-10 else "daily_reject"
                    log.append(dict(at=t,event=reason,planned_eur=planned,remaining_eur=remaining))
                    continue
            if balance-cost<margin:
                log.append(dict(at=t,event="margin_reject",margin_eur=margin))
                continue
            position=(side,t,fill)
            log.append(dict(at=t,event="entry",side=side,price=fill,margin_eur=margin))
            if sizing:
                log[-1]["lots"]=lots
        if position is None:
            continue
        side,opened,entry=position
        exit_price=(bid if side==1 else ask)-side*cfg.slip_points
        net=round(side*(exit_price-entry)-cfg.commission_points,10)
        usd=net*units
        equity=balance+usd*cfg.eur_per_usd
        peak=max(peak,equity)
        dd=max(dd,peak-equity)
        if limits and not halted and equity<=cfg.starting_eur-limits.daily_eur:
            halted=True
            log.append(dict(at=t,event="daily_limit",equity_eur=equity))
        if trigger is None:
            reason=("daily_limit" if halted else "sl" if net<=-cfg.stop_points else "tp" if net>=cfg.target_points
                    else "timeout" if t>=opened+cfg.horizon_ms else None)
            if reason:
                trigger=(t,reason)
                log.append(dict(at=t,event="trigger",reason=reason,points=net))
        if trigger and t>=trigger[0]+cfg.latency_ms:
            balance=equity
            log.append(dict(at=t,event="exit",reason=trigger[1],price=exit_price,
                            points=net,usd=usd,eur=usd*cfg.eur_per_usd,balance_eur=balance))
            position=trigger=None
    if pending or position or idx<len(schedule):
        raise ValueError("incomplete replay")
    return dict(events=log,balance_eur=balance,max_drawdown_eur=dd)


def smoke_inputs():
    import os
    os.environ.setdefault("POLARS_MAX_THREADS","6")
    import build_causal_shocks as build
    from bridge_drill import specs
    from pathlib import Path
    import json
    path=build.path_for("2026-09-01")
    ref=Path("reports/receiver_v12d25_e97302e2166f4a33b6143e6aa3266da8/config.json")
    sha=build.v.sha(path)
    if sha!=json.loads(ref.read_text())["tick_sha"]:
        raise ValueError("tick archive changed")
    start=1788270300000
    ticks=(build.pl.scan_parquet(path).select("time_msc","bid","ask")
           .filter(build.pl.col("time_msc").is_between(start-10000,start+300000)).collect())
    spec=specs(Path("data/metadata"))["NAS100.r"]
    decisions=[(start,1),(start+120000,-1)]
    return path,sha,ticks,spec,decisions


def smoke():
    import uuid
    from pathlib import Path
    path,sha,ticks,spec,decisions=smoke_inputs()
    import build_causal_shocks as build
    cfg=Scenario()
    result=replay(ticks.iter_rows(),decisions,spec,cfg)
    out=Path("reports")/("paper_v12d32_"+uuid.uuid4().hex)
    out.mkdir()
    build.d.atomic(out/"report.json",dict(source=str(path),sha=sha,contract=spec,
        assumptions=asdict(cfg),decisions=decisions,ticks=len(ticks),result=result,
        status="complete",purpose="execution smoke only"))
    print(out,len(ticks),result)


if __name__=="__main__":
    smoke()
