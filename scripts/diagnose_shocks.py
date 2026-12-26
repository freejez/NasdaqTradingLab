"""D.6 observational analysis. Never train or select thresholds here."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_causal_shocks as build
from build_causal_shocks import d,v,T,np,pl,json,uuid,time
from shock_robustness import draws
import pandas as pd

SOURCE=Path("reports/shock_v12d4_f3be3ece01d849b0b64f86550ecaf079")
PLAN=Path("docs/plans/V1.2D.6_SHOCK_DIAGNOSTICS.md")
FEATURES=["past_rv_60s","spread","tick_frequency_60"]
BINS=[0,.001,.005,.01,.025,.05,.1,.2,.4,.6,.8,1.000001]


def firsts(events,seg,direction,gap,same=False):
    if not len(events):
        return np.zeros(0,bool)
    new=(np.diff(events)>gap*1000)|(np.diff(seg)!=0)
    if same:
        new |= np.diff(direction)!=0
    return np.r_[True,new]


def latest(signals,events):
    i=signals.searchsorted(events,"left")-1
    if not len(signals):
        return np.full(len(events),-1)
    return np.where((i>=0)&(events-signals[i]<=60000),signals[i],-1)


def run_start(i,delta,seg):
    sign=np.sign(delta[i])
    while i>0 and seg[i-1]==seg[i] and sign*delta[i-1]>=25:
        i-=1
    return i if i and seg[i-1]==seg[i] else None


def category(hit,initial,peak):
    if hit:
        return "hit"
    if abs(initial)>=75:
        return "already_active"
    if peak>=75:
        raise ValueError("unmatched onset")
    return "near_60_75" if peak>=60 else "moderate_40_60" if peak>=40 else "below_40"


def dense(day,expected):
    path=build.path_for(day)
    q=pl.read_parquet(path,columns=["time_msc","bid","ask"]).sort("time_msc",maintain_order=True)
    t,b,a=[q[c].to_numpy() for c in q.columns]
    grid,flags,seg=d.core.dense_shocks(t,b,a)
    valid=np.isfinite(b)&np.isfinite(a)&(b>0)&(a>=b)
    t=t[valid]
    mid=(b[valid]+a[valid])/2
    p=mid[t.searchsorted(grid,"left")-1]
    delta=p-mid[t.searchsorted(grid-60000,"left")-1]
    ix=np.flatnonzero(flags)
    if not np.array_equal(grid[ix],expected) or np.any(np.abs(delta[ix])<75):
        raise ValueError("event mismatch "+day)
    return grid,ix,seg,p,delta


def analyze_day(day,frame,reference,records,alerts,clusters):
    grid,ix,seg,price,delta=dense(day,reference)
    events=grid[ix]
    side=np.sign(delta[ix])
    masks={(gap,same):firsts(events,seg[ix],side,gap,same)
           for gap,same in [(0,False),(30,False),(60,False),(120,False),(300,False),(60,True)]}
    starts=[run_start(i,delta,seg) for i in ix]
    t=frame[T].to_numpy()
    y=frame.y.to_numpy()
    ok=np.isfinite(y)
    truth=events.searchsorted(t+60000,"right")>events.searchsorted(t,"right")
    if not np.array_equal(truth[ok],y[ok]):
        raise ValueError("label mismatch "+day)
    eligible=latest(t[ok],events)>=0
    for model in v.NAMES:
        fire=frame[model+"_fire"].to_numpy()
        if np.any(np.diff(t[fire])<60000):
            raise ValueError("cooldown")
        s=t[fire&ok]
        match=latest(s,events)
        for (gap,same),mask in masks.items():
            clusters.append(dict(day=day,model=model,gap=gap,same=same,total=int(mask.sum()),
                eligible=int((mask&eligible).sum()),caught=int((mask&(match>=0)).sum())))
        for j,ev in enumerate(events):
            start=starts[j]
            a=match[j]
            row=t.searchsorted(a)
            speed=side[j]*frame.velocity_5.iat[row] if a>=0 else None
            accel=side[j]*frame.acceleration_5.iat[row] if a>=0 else None
            records.append(dict(day=day,model=model,event_ms=ev,direction=side[j],
                aligned_speed=speed,aligned_acceleration=accel,
                first=bool(masks[60,False][j]),eligible=bool(eligible[j]),caught=bool(a>=0),
                alert_ms=a,lead_s=(ev-a)/1000 if a>=0 else None,
                initial=delta[grid.searchsorted(a)] if a>=0 else None,
                lead_to_25=(grid[start]-a)/1000 if a>=0 and start is not None else None))
        for j in np.flatnonzero(fire&ok):
            i=grid.searchsorted(t[j])
            if grid[i]!=t[j] or grid[i+60]!=t[j]+60000 or seg[i+60]!=seg[i]:
                raise ValueError("coverage mismatch")
            peak=np.max(np.abs(delta[i+1:i+61]))
            excursion=np.max(np.abs(price[i+1:i+61]-price[i]))
            alerts.append(dict(day=day,model=model,signal_ms=t[j],p=frame[model].iat[j],
                initial=delta[i],peak=peak,excursion=excursion,hit=bool(y[j]),
                category=category(y[j],delta[i],peak),
                first_hit=bool(np.any((events>t[j])&(events<=t[j]+60000)&masks[60,False]))))


def describe(x,thresholds):
    for k in FEATURES:
        x[k+"_band"]=np.select([x[k].isna(),x[k]<=thresholds[k]],["missing","low"],default="high")
    local=pd.to_datetime(x[T],unit="ms",utc=True).dt.tz_convert("America/New_York")
    minutes=local.dt.hour*60+local.dt.minute
    x["session"]=np.select([minutes<570,minutes<630,minutes<960],
                           ["before_0930","0930_1030","1030_1600"],default="after_1600")
    x["month"]=local.dt.tz_convert("UTC").dt.month
    x["overall"]="all"
    return x


def calibration(frame):
    stats=[]
    curves=[]
    dims=["overall","month","session"]+[k+"_band" for k in FEATURES]
    for model in v.NAMES:
        x=frame[frame.y.notna()].copy()
        x["bin"]=np.searchsorted(BINS,x[model],side="right")-1
        for dim in dims:
            for group,g in x.groupby(dim):
                key=dict(model=model,dimension=dim,group=str(group))
                b=g.groupby("bin").agg(n=("y","size"),rate=("y","mean"),forecast=(model,"mean"))
                for i,r in b.iterrows():
                    curves.append(dict(**key,lower=BINS[i],upper=min(1,BINS[i+1]),n=int(r.n),
                                       forecast=r.forecast,rate=r.rate))
                a=g[g[model+"_fire"]]
                stats.append(dict(**key,n=len(g),rate=g.y.mean(),forecast=g[model].mean(),
                    bias=(g[model]-g.y).mean(),brier=((g[model]-g.y)**2).mean(),
                    ece=(b.n*(b.forecast-b.rate).abs()).sum()/len(g),alerts=len(a),
                    hits=int(a.y.sum()),precision=a.y.mean()))
    return pd.DataFrame(stats),pd.DataFrame(curves)


def ratios(a,b,idx):
    den=b[idx].sum(1)
    keep=den>0
    values=a[idx].sum(1)[keep]/den[keep]
    return np.quantile(values,[.025,.975]) if len(values) else [np.nan,np.nan]


def summarize(c,e,a):
    rows=[]
    for omit in (False,True):
        sub=c[c.day.str.slice(5,7)!="06"] if omit else c
        for model in v.NAMES:
            m=sub[sub.model==model]
            days=m.day.unique()
            idx=draws(np.array([int(day[5:7]) for day in days]),5)
            ag=a[(a.model==model)&a.day.isin(days)]
            ev=e[(e.model==model)&e.day.isin(days)]
            for (gap,same),g in m.groupby(["gap","same"]):
                g=g.set_index("day").loc[days]
                lo,hi=ratios(g.caught.to_numpy(),g.eligible.to_numpy(),idx)
                rows.append(dict(model=model,no_june=omit,metric=f"recall_{gap}_{same}",
                    total=g.total.sum(),n=g.eligible.sum(),positive=g.caught.sum(),
                    value=g.caught.sum()/g.eligible.sum(),low=lo,high=hi))
            first=ev[ev["first"]&ev.caught]
            measurable=first[first.lead_to_25.notna()]
            for metric,table,mask in [
                ("precision",ag,ag.hit),("first_precision",ag,ag.first_hit),
                ("before_25",measurable,measurable.lead_to_25>0),
                ("quiet_before_25",measurable,(measurable.lead_to_25>0)&(measurable.initial.abs()<25)),
                ("active_at_alert",ag,ag.initial.abs()>=75)]:
                daily=table.assign(value=mask).groupby("day").value.agg(["sum","size"]).reindex(days,fill_value=0)
                lo,hi=ratios(daily["sum"].to_numpy(),daily["size"].to_numpy(),idx)
                rows.append(dict(model=model,no_june=omit,metric=metric,total=len(table),
                    n=len(table),positive=int(mask.sum()),value=mask.mean(),low=lo,high=hi))
    return pd.DataFrame(rows)


def main():
    start=time.monotonic()
    out=d.R/("shock_v12d6_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    cache=Path(json.loads((SOURCE/"config.json").read_text())["cache"])
    audit=json.loads((SOURCE/"audit.json").read_text())
    if not (SOURCE/"complete.json").exists():
        raise ValueError("uncommitted source")
    for row in audit:
        build.path_for(row["day"])
        if v.sha(cache/(row["day"]+".parquet"))!=row["sha"]:
            raise ValueError("cache mismatch")
    history=pl.read_parquet([cache/(r["day"]+".parquet") for r in audit if r["day"]<"2026-03-01"],columns=FEATURES)
    thresholds={k:float(np.nanmedian(history[k].to_numpy())) for k in FEATURES}
    d.atomic(out/"config.json",dict(source=str(SOURCE),cache=str(cache),plan=v.sha(PLAN),script=v.sha(Path(__file__)),
        medians=thresholds,seed=42,threads=6,blocks=5,replicates=2000,bins=BINS,
        inputs=[r["day"] for r in audit],models=v.NAMES))
    records,alerts,clusters,frames=[],[],[],[]
    for month in range(3,10):
        folder=SOURCE/f"2026-{month:02}"
        checks=json.loads((folder/"done.json").read_text())["checks"]
        for name in ("alerts.parquet","predictions.parquet","events.csv"):
            if v.sha(folder/name)!=checks[name]:
                raise ValueError(name)
        pred=pl.read_parquet(folder/"predictions.parquet")
        fired=pl.read_parquet(folder/"alerts.parquet")
        days=[r for r in audit if r["day"].startswith(folder.name)]
        signals=pl.read_parquet([cache/(r["day"]+".parquet") for r in days],
                                columns=[T,"velocity_5","acceleration_5"]+FEATURES)
        if not (signals[T].equals(pred[T]) and signals[T].equals(fired[T])):
            raise ValueError("alignment")
        x=pd.DataFrame(signals.to_dict(as_series=False))
        x["y"]=pred["y60"].to_numpy()
        for name in v.NAMES:
            x[name]=pred[name+"_60"].to_numpy()
            x[name+"_fire"]=fired[name+"_all_0.99"].to_numpy()
        frames.append(x)
        pos=len(clusters)
        offset=len(alerts)
        for r in days:
            ts=d.stamp(r["day"])
            analyze_day(r["day"],x[(x[T]>=ts)&(x[T]<ts+86400000)],r["events"],records,alerts,clusters)
        legacy=pd.read_csv(folder/"events.csv")
        for model in v.NAMES:
            row=legacy[(legacy.model==model)&(legacy.subset=="all")&(legacy.q==.99)].iloc[0]
            raw=[g for g in clusters[pos:] if g["model"]==model and g["gap"]==0]
            rows=[r for r in alerts[offset:] if r["model"]==model]
            if any(sum(r[k] for r in raw)!=row[k] for k in ["eligible","caught"]) or len(rows)!=row.alerts or sum(not r["hit"] for r in rows)!=row["false"]:
                raise ValueError("historical count mismatch")
        print(folder.name,len(x),flush=True)
    e,a,c=map(pd.DataFrame,(records,alerts,clusters))
    stats,curves=calibration(describe(pd.concat(frames,ignore_index=True),thresholds))
    tables=dict(events=e,alerts=a,clusters=c,summary=summarize(c,e,a),regimes=stats,reliability=curves)
    for name,table in tables.items():
        d.atomic(out/(name+".csv"),pl.DataFrame(table.to_dict("list")))
    d.atomic(out/"complete.json",dict(seconds=time.monotonic()-start,verified_months=7))


if __name__=="__main__":
    main()
