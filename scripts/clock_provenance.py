"""Read-only D.37 historical clock and minute reconciliation."""
import os
for key in ("POLARS_MAX_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ.setdefault(key,"6")
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from uuid import uuid4
import numpy as np
import polars as pl
if __package__:
    from .collect_history import bounds, days
else:
    from collect_history import bounds, days

BASE=Path("data/raw/live/VantageMarkets-Live_4/NAS100.r")
PRIOR=Path("reports/daily_v12d35_5119937f649f453cbe171fc1d81e2a00/report.json")
DATES=list(days(date(2025,12,1),date(2026,10,1)))
COLS={"ticks":["time_msc","time","bid","ask"],"M1":["time","open","high","low","close","tick_volume"]}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def metadata(frame,kind,day):
    scale=1000 if kind=="ticks" else 1
    t=frame[COLS[kind][0]].to_numpy()
    start,end=[int(x.timestamp())*scale for x in bounds(day)]
    if not len(t) or np.any(np.diff(t)<0) or not start<=t[0]<=t[-1]<end:
        raise ValueError(f"invalid partition {day} {kind}")
    if kind=="M1" and (np.any(t%60) or np.any(np.diff(t)==0)):
        raise ValueError("invalid M1 grid")
    info=dict(count=len(t),first=int(t[0]),last=int(t[-1]),
              max_gap=int(np.diff(t).max()) if len(t)>1 else None)
    if kind=="ticks":
        b,a=frame["bid"].to_numpy(),frame["ask"].to_numpy()
        info["invalid_quotes"]=int((~((b>0)&(a>=b)&np.isfinite(a))).sum())
    return info


def reconcile(ticks,bars,seconds=60):
    t=ticks["time_msc"].to_numpy()
    b=ticks["bid"].to_numpy()
    minute=t//(seconds*1000)*seconds
    idx=np.r_[0,np.flatnonzero(np.diff(minute))+1]
    starts=minute[idx]
    times=bars["time"].to_numpy()
    common,i,j=np.intersect1d(starts,times,assume_unique=True,return_indices=True)
    counts=np.diff(np.r_[idx,len(t)])
    rebuilt=np.column_stack([b[idx],np.maximum.reduceat(b,idx),np.minimum.reduceat(b,idx),b[idx+counts-1]])
    actual=bars.select(["open","high","low","close"]).to_numpy()
    bad=np.any(~np.isclose(rebuilt[i],actual[j],atol=1e-8,rtol=0),axis=1)
    volumes=bars["tick_volume"].to_numpy()[j]
    gap=np.diff(t)
    absent=np.setdiff1d(starts,times)
    window=(starts%86400>=44400)&(starts%86400<45060)
    return dict(seconds_mismatch=int((ticks["time"].to_numpy()!=t//1000).sum()),
        window_missing=int(np.isin(starts[window],absent).sum()),
        window_bad=int(bad[window[i]].sum()),
        ties=int((gap==0).sum()),gaps_gt30s=int((gap>30000).sum()),
        common=len(common),ticks_only=len(starts)-len(common),bars_only=len(times)-len(common),
        bid_ohlc_mismatch=int(bad.sum()),volume_mismatch=int((counts[i]!=volumes).sum()),
        examples=dict(bid=common[bad][:5].tolist(),volume=common[counts[i]!=volumes][:5].tolist(),
                      bars_only=np.setdiff1d(times,common)[:5].tolist(),
                      ticks_only=np.setdiff1d(starts,common)[:5].tolist()))


def run():
    root=Path("reports")/("clock_v12d37_"+uuid4().hex)
    root.mkdir()
    print(root,flush=True)
    prior={r["day"]:r["sha"] for r in json.loads(PRIOR.read_text())["rows"]}
    scope={str(d) for d in DATES}
    history=defaultdict(list)
    with (BASE/"manifest.jsonl").open(encoding="utf8") as f:
        for line in f:
            match=re.search(r'"date"\s*:\s*"(\d{4}-\d{2}-\d{2})"',line)
            if not match:
                raise ValueError("manifest date absent")
            if match[1] not in scope:
                continue
            r=json.loads(line)
            if r["date"] in scope and r["kind"] in COLS:
                history[r["date"],r["kind"]].append(r)
    totals=Counter()
    previous=None
    rows=[]
    for d in DATES:
        row=dict(day=str(d))
        frames={}
        for kind,cols in COLS.items():
            path=BASE/kind/d.strftime("year=%Y/month=%m/day=%d.parquet")
            records=history[str(d),kind]
            saved=[r for r in records if r["status"]=="saved"]
            statuses=Counter(r["status"] for r in records)
            totals.update({kind+"_"+k:v for k,v in statuses.items()})
            details=dict(attempts=dict(statuses),path=str(path))
            row[kind]=details
            if not path.exists():
                status="empty" if records and not saved and records[-1]["status"]=="empty" else "missing"
                totals[kind+"_"+status+"_days"]+=1
                details["state"]=status
                continue
            frame=pl.read_parquet(path,columns=cols)
            meta=metadata(frame,kind,d)
            sha=digest(path)
            mismatch=[k for k,v in meta.items() if not saved or saved[-1].get(k)!=v]
            details.update(state="present",sha=sha,metadata=meta,mismatch=mismatch,
                           saved_at=saved[-1]["timestamp"] if saved else None)
            totals[kind+"_days"]+=1
            totals[kind+"_rows"]+=len(frame)
            totals[kind+"_mismatches"]+=bool(mismatch)
            frames[kind]=frame
            if kind=="ticks":
                totals["invalid_quotes"]+=meta["invalid_quotes"]
                if str(d) in prior:
                    totals["prior_checked"]+=1
                    totals["prior_changed"]+=sha!=prior[str(d)]
                if previous is not None:
                    row["boundary_ms"]=meta["first"]-previous
                previous=meta["last"]
        if len(frames)==2:
            metrics=reconcile(frames["ticks"],frames["M1"])
            row["metrics"]=metrics
            totals.update({k:v for k,v in metrics.items() if k!="examples"})
            if any(metrics[k] for k in ("ticks_only","bars_only","bid_ohlc_mismatch")):
                p=BASE/"M5"/d.strftime("year=%Y/month=%m/day=%d.parquet")
                if p.exists():
                    m5=pl.read_parquet(p,columns=COLS["M1"])
                    metadata(m5,"M1",d)
                    if ((m5["time"]%300)!=0).any():
                        raise ValueError("invalid M5 grid")
                    row["m5_sha"]=digest(p)
                    row["m5_check"]=reconcile(frames["ticks"],m5,300)
        elif frames:
            totals["unpaired_days"]+=1
        rows.append(row)
    report=dict(status="complete",totals=dict(totals),rows=rows,prior=str(PRIOR),
                collector=digest(Path("scripts/collect_history.py")),script=digest(Path(__file__)))
    tmp=root/"report.tmp"
    tmp.write_text(json.dumps(report,indent=2))
    tmp.replace(root/"report.json")
    print(totals)


if __name__=="__main__":
    run()

