"""D.7 targets, causal risk sets and isolated schedule proxy."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import diagnose_shocks as diag
from diagnose_shocks import d,v,T,pl,np,json,pd,time,uuid
from build_economic_context import context

LEVELS=(40,60,75)
PLAN=Path("docs/plans/V1.2D.7_FIRST_ONSET.md")
IMPACT=d.R/"economic_impact_v121"
CAL=d.C+["seconds_to_next_high","event_count_next_60s"]


def calendar():
    count=json.loads((IMPACT/"audit.json").read_text())["clusters_in_period"]
    data=pd.read_csv(IMPACT/"clusters.csv",nrows=count)
    rows={int(r["cluster_ms"]):r for r in data.to_dict("records")}
    if len(rows)!=count or not all(d.stamp("2025-12-01")<=k<d.stamp("2026-10-01") for k in rows):
        raise ValueError("calendar scope")
    return rows


def labels(s,grid,seg,delta,level,previous):
    active=np.abs(delta)>=level
    ix=np.flatnonzero(active & (np.abs(previous)<level))
    onset=grid[ix]
    first=diag.firsts(onset,seg[ix],np.sign(delta[ix]),60)
    events=onset[first]
    k=grid.searchsorted(s)
    valid=(k<len(grid))
    valid[valid]=grid[k[valid]]==s[valid]
    eligible=np.zeros(len(s),bool)
    ids=np.flatnonzero(valid&(k>=60))
    j=k[ids]
    eligible[ids]=(seg[j]==seg[j-60])&(~active[j])&(
        onset.searchsorted(s[ids],"right")==onset.searchsorted(s[ids]-60000,"right"))
    y=diag.build.targets(s,grid,seg,events,60)
    starts=[]
    for i in ix[first]:
        z=diag.run_start(i,delta,seg)
        starts.append(int(grid[z]) if z is not None else -1)
    return eligible,y,events,starts


def main():
    clusters=calendar()
    source=diag.SOURCE
    cache=Path(json.loads((source/"config.json").read_text())["cache"])
    audit=json.loads((source/"audit.json").read_text())
    root=d.R/("first_onsets_"+uuid.uuid4().hex)
    root.mkdir()
    print(root,flush=True)
    d.atomic(root/"config.json",dict(source=str(source),cache=str(cache),calendar=str(IMPACT),
        count=len(clusters),proxy_only=True,levels=list(LEVELS),plan=v.sha(PLAN),script=v.sha(Path(__file__)),
        days=[r["day"] for r in audit],threads=6))
    d.atomic(root/"schedule.csv",pl.DataFrame(list(clusters.values())))
    frames=[]
    records=[]
    for i,r in enumerate(audit):
        day=r["day"]
        path=diag.build.path_for(day)
        file=cache/(day+".parquet")
        if v.sha(file)!=r["sha"]:
            raise ValueError("cache changed")
        x=pl.read_parquet(file,columns=[T]+d.F)
        t=x[T].to_numpy()
        grid,ix,seg,mid,delta=diag.dense(day,r["events"])
        # First dense row needs the state just before the retained grid.
        previous=np.roll(delta,1)
        edges=np.r_[0,np.flatnonzero(np.diff(seg))+1]
        q=pl.read_parquet(path,columns=["time_msc","bid","ask"]).sort("time_msc",maintain_order=True)
        a,b,c=[q[k].to_numpy() for k in q.columns]
        ok=np.isfinite(b)&np.isfinite(c)&(b>0)&(c>=b)
        a=a[ok]
        p=(b[ok]+c[ok])/2
        previous[edges]=p[a.searchsorted(grid[edges]-1000)-1]-p[a.searchsorted(grid[edges]-61000)-1]
        fields={}
        for h in LEVELS:
            risk,y,ev,starts=labels(t,grid,seg,delta,h,previous)
            if h==75 and not np.array_equal(ev,grid[ix][diag.firsts(grid[ix],seg[ix],np.sign(delta[ix]),60)]):
                raise ValueError("D.6 mismatch")
            y[t+60000>=d.stamp(day)+86400000]=np.nan
            fields[f"risk{h}"]=risk
            fields[f"y{h}"]=y
            records.extend(dict(day=day,level=h,event_ms=int(e),run25_ms=z) for e,z in zip(ev,starts))
        frames.append(x.with_columns(*[pl.Series(k,val) for k,val in fields.items()]))
        if i%40==0:
            print(day,flush=True)
    z=pl.concat(frames,how="vertical_relaxed")
    t=z[T].to_numpy()
    if np.any(np.diff(t)<=0):
        raise ValueError("unordered signals")
    proxy=context(t,clusters,[],True)
    local=pd.to_datetime(t,unit="ms",utc=True).tz_convert("America/New_York")
    mins=local.hour*60+local.minute
    session=np.select([mins<570,mins<630,mins<960],[0,1,2],default=3)
    z=z.with_columns(pl.Series("session",session),
        *[pl.Series(k,proxy[k]) for k in CAL],
        (pl.col("velocity_60").abs()*60).alias("distance"),
        pl.col("velocity_5").abs().alias("speed"),
        pl.col("acceleration_5").abs().alias("accel"))
    d.atomic(root/"features.parquet",z)
    d.atomic(root/"events.parquet",pl.DataFrame(records))
    d.atomic(root/"complete.json",{f:v.sha(root/f) for f in ["features.parquet","events.parquet","schedule.csv"]})


if __name__=="__main__":
    main()
