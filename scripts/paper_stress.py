"""D.33 deterministic stress checks. No fitting or signal selection."""
import os
for key in ("POLARS_MAX_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ.setdefault(key,"6")
import sys
import uuid
from dataclasses import asdict
from itertools import product
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from research.validation import trade
if __package__:
    from .paper_ledger import Scenario, Limits, replay, smoke_inputs
else:
    from paper_ledger import Scenario, Limits, replay, smoke_inputs


def compare(spec):
    rows=[]
    for side,move,reverse in product((1,-1),(12,-8,0),(False,True)):
        t=np.arange(0,601000,100)
        b=np.full(len(t),100.,dtype=float)
        b[t>=500]+=side*move
        if reverse:
            b[t>=(600 if move else 60300)]=100.-side*4
        a=b+1
        candidate=dict(direction=side,mode="continuation",horizon=60,tp_points=10,sl_points=10)
        old=trade(t,b,a,0,candidate)
        result=replay(zip(t.tolist(),b.tolist(),a.tolist()),[(0,side)],spec)
        entry,trigger,close=result["events"][1:]
        if (entry["at"]!=old["entry_ms"] or trigger["at"]!=old["exit_ms"]
                or trigger["points"]!=old["pnl"] or close["at"]!=trigger["at"]+200
                or (close["points"]!=old["pnl"]) != reverse):
            raise ValueError("unexpected legacy divergence")
        rows.append(dict(side=side,move=move,reverse=reverse,legacy=old,exit=close))
    return rows


def run():
    path,sha,frame,spec,decisions=smoke_inputs()
    import build_causal_shocks as build
    checks=compare(spec)
    rows=[]
    limits=Limits(1.,1.5)
    for extra in (0,1,3):
        ticks=[(t,bid,round(ask+extra,2)) for t,bid,ask in frame.iter_rows()]
        for latency,slip in product((50,100,200,500,1000),(.1,.25,1.)):
            cfg=Scenario(latency_ms=latency,slip_points=slip)
            for guard in (None,limits):
                result=replay(ticks,decisions,spec,cfg,guard)
                rows.append(dict(extra_spread=extra,scenario=asdict(cfg),guarded=bool(guard),
                                 pnl_eur=round(result["balance_eur"]-cfg.starting_eur,8),**result))
    root=Path("reports")/("paper_stress_v12d33_"+uuid.uuid4().hex)
    root.mkdir()
    build.d.atomic(root/"report.json",dict(source=str(path),sha=sha,contract=spec,
        decisions=decisions,limits=asdict(limits),ticks=len(frame),legacy=checks,
        runs=rows,status="complete",purpose="execution sensitivity only"))
    print(root,len(checks),len(rows))
    from collections import Counter
    for guard in (False,True):
        group=[r for r in rows if r["guarded"]==guard]
        pnl=[r["pnl_eur"] for r in group]
        print(guard,min(pnl),max(pnl),Counter(e["event"] for r in group for e in r["events"]))


if __name__=="__main__":
    run()
