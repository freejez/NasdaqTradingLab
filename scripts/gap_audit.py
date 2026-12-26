"""D.36 retrospective coverage audit. No calendar fields enter a model."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo
if __package__:
    from .paper_daily import paired
else:
    from paper_daily import paired

PRIOR=Path("reports/daily_v12d35_5119937f649f453cbe171fc1d81e2a00/report.json")
PLAN=Path("docs/plans/V1.2D.36_GAPS.md")
AGES=(500,1000,2000,5000)
WINDOWS=(5,15,60)


def anchors():
    for month,jobs,cpi in ((3,6,11),(6,5,10),(7,2,14),(8,7,12)):
        for day,code in ((jobs,"nonfarm-payrolls"),(cpi,"consumer-price-index")):
            local=datetime(2026,month,day,8,30,tzinfo=ZoneInfo("America/New_York"))
            yield dict(ms=int(local.timestamp()*1000),code=code,
                       url=f"https://www.bls.gov/schedule/2026/{month:02d}_sched.htm")


def family(codes):
    if not codes:
        return "none"
    groups=set()
    for code in codes.split("|"):
        for name,terms in [
            ("labor",("jobless","payroll","earnings","employment","labor-force","weekly-hours","participation","u6-")),
            ("prices",("price-index","inflation","pce-")),
            ("housing",("building-permits","housing-starts")),
            ("demand",("retail-","personal-","durable-goods")),
            ("trade",("imports","exports","trade-balance","current-account")),
            ("activity",("gdp","manufacturing","productivity","fed-"))]:
            if any(k in code for k in terms):
                groups.add(name)
                break
        else:
            groups.add("other")
    return "mixed" if len(groups)>1 else groups.pop()


def inspect_window(ticks,start,seconds):
    end=start+seconds*1000
    prev=None
    gaps=[]
    jumps=[]
    last=None
    for t,b,a in ticks:
        if t>=end:
            break
        if not 0<b<=a<float("inf") or (last is not None and t<last):
            raise ValueError("invalid tick stream")
        last=t
        mid=(b+a)/2
        if t<start:
            prev=t,mid
            continue
        if prev is None:
            return dict(reason="no_prior")
        gaps.append(t-prev[0])
        jumps.append(abs(mid-prev[1]))
        prev=t,mid
    if not gaps:
        return dict(reason="empty")
    return dict(first=gaps[0],interior=max(gaps[1:],default=0),tail=end-prev[0],
                peak=round(max(jumps),8),ticks=len(gaps))


def check(w,ms):
    if "reason" in w:
        return w["reason"]
    return next((k for k in ("first","interior","tail") if w[k]>ms),"ok")


def delta(rows,seconds,ms):
    valid=[]
    failures=Counter()
    for r in rows:
        a,b=r["windows"][str(seconds)]
        for label,w in (("target",a),("control",b)):
            failures[label+"_"+check(w,ms)]+=1
        if check(a,ms)==check(b,ms)=="ok":
            valid.append(a["peak"]-b["peak"])
    return dict(days=len(rows),coverage=dict(failures),**paired(valid))


def run():
    import build_causal_shocks as build
    import calendar_liquidity as cal
    pl=build.pl
    prior=json.loads(PRIOR.read_text())
    events={int(r.cluster_ms):r.codes for r in cal.schedule().itertuples()}
    if build.v.sha(cal.prev.DATA/"schedule.csv")!=prior["calendar"]:
        raise ValueError("calendar changed")
    checks=list(anchors())
    for item in checks:
        item["match"]=item["code"] in events.get(item["ms"],"").split("|")
    rows=[]
    for old in prior["rows"]:
        day=old["day"]
        path=build.path_for(day)
        if build.v.sha(path)!=old["sha"]:
            raise ValueError("source changed")
        at=old["signal_ms"]+5000
        ctrl=at-600000
        ts=pl.col("time_msc")
        ticks=(pl.scan_parquet(path).select("time_msc","bid","ask")
               .filter(ts.is_between(ctrl-10000,ctrl+60000)|ts.is_between(at-15000,at+60000))
               .collect().rows())
        available=[t for t,_,_ in ticks if at-15000<=t<at-5000]
        age=at-5000-available[-1] if available else None
        windows={str(s):[inspect_window(ticks,x,s) for x in (at,ctrl)] for s in WINDOWS}
        for w,k in zip(windows["5"],("jump","control")):
            if (w["peak"] if check(w,1000)=="ok" else None)!=old[k]:
                raise ValueError(f"D.35 mismatch {day} {k}")
        codes=events.get(at,"")
        rows.append(dict(day=day,age=age,codes=codes,family=family(codes),windows=windows))
    grid={f"{s}s_{m}ms":{label:delta([r for r in rows if bool(r["codes"])==flag],s,m)
          for label,flag in (("event",True),("none",False))} for s in WINDOWS for m in AGES}
    groups={k:delta([r for r in rows if r["family"]==k],5,1000)
            for k in sorted({r["family"] for r in rows})}
    ages={str(m):sum(r["age"] is None or r["age"]>m for r in rows) for m in AGES}
    out=Path("reports")/("gap_v12d36_"+uuid4().hex)
    out.mkdir()
    build.d.atomic(out/"report.json",dict(status="complete",plan=build.v.sha(PLAN),
        prior=str(PRIOR),prior_sha=build.v.sha(PRIOR),anchors=checks,grid=grid,
        groups=groups,stale=ages,rows=rows,seed=35,replicates=5000))
    print(out,len(rows),sum(x["match"] for x in checks),ages)
    print(delta(rows,5,1000))
    print({k:(v["days"],v["n"]) for k,v in groups.items()})
    for k,v in grid.items():
        a=v["event"]
        print(k,a["n"],round(a.get("mean",0),3),v["none"]["n"])


if __name__=="__main__":
    run()
