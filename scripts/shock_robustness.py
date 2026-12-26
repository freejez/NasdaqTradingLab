"""D.2 paired sensitivity and retrospective event-budget analysis."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import train_shocks as d
import numpy as np
import pandas as pd
import json, hashlib, uuid, time

SOURCE=d.R/"shock_v12d1_26d41089384d41ca92f74d9856fb53cc"
MODELS=["Ensemble_raw","LogTechnical_platt","LogTechnical_isotonic",
        "LogPast_platt","LogPast_isotonic"]
POPS=["all","early","strong"]
MONTHS=list(range(3,10))


def spaced(t,mask,seconds):
    if not seconds:
        return mask.copy()
    result=np.zeros(len(t),bool)
    next_ms=0
    for i in np.flatnonzero(mask):
        if t[i]>=next_ms:
            result[i]=True
            next_ms=t[i]+1000*seconds
    return result


def draws(months,size,reps=2000):
    """Circular moving blocks within each month, preserving month weights."""
    rng=np.random.default_rng(42)
    pieces=[]
    for month in np.unique(months):
        ix=np.flatnonzero(months==month)
        k=(len(ix)+size-1)//size
        start=rng.integers(len(ix),size=(reps,k,1))
        blocks=ix[(start+np.arange(size))%len(ix)]
        pieces.append(blocks.reshape(reps,-1)[:,:len(ix)])
    return np.concatenate(pieces,axis=1)


def paired(frame):
    rows=[]
    for (h,pop),g in frame.groupby(["h","subset"]):
        matrix=g.pivot(index=["month","day"],columns="model",values="brier")
        if matrix.isna().any().any() or (g.groupby("day").n.nunique()!=1).any():
            raise ValueError("unpaired observations")
        weights=g.groupby(["month","day"]).n.first().reindex(matrix.index)
        for omit in (False,True):
            x=matrix.drop(index=6,level="month") if omit else matrix
            n=weights.loc[x.index].to_numpy()
            for block in (3,5,10):
                idx=draws(x.index.get_level_values("month").to_numpy(),block)
                denom=n[idx].sum(1)
                for ref in MODELS[1:]+["Volatility_raw"]:
                    diff=(x[MODELS[0]]-x[ref]).to_numpy()
                    lo,hi=np.quantile((diff*n)[idx].sum(1)/denom,[.025,.975])
                    rows.append(dict(h=h,subset=pop,no_june=omit,block=block,
                        reference=ref,days=len(n),n=n.sum(),ensemble=np.average(x[MODELS[0]],weights=n),
                        baseline=np.average(x[ref],weights=n),delta=np.average(diff,weights=n),
                        low=lo,high=hi))
    return pd.DataFrame(rows)


def replay(folder,dates,month):
    frame=d.pl.read_parquet(folder/"predictions_60.parquet")
    metrics=pd.read_csv(folder/"metrics.csv")
    rules=metrics.query("h==60 and variant=='projected'").set_index(["model","subset"])
    parts=[d.day(d.MARKET/(day+".parquet")) for day in dates]
    z=d.pl.concat([x[0] for x in parts],how="vertical_relaxed")
    events=np.concatenate([x[1] for x in parts])
    t=frame[d.T].to_numpy()
    if not np.array_equal(t,z[d.T].to_numpy()):
        raise ValueError("timestamps differ")
    ok=np.isfinite(frame["label"].to_numpy())
    truth=(events.searchsorted(t+60000,"right")>events.searchsorted(t,"right"))
    if not np.array_equal(truth[ok],frame["label"].to_numpy()[ok]):
        raise ValueError("dense event mismatch")
    rows=[]
    alerts=[]
    masks=d.subsets(z)
    for pop in POPS:
        keep=masks[pop]&ok
        s=t[keep]
        for model in MODELS:
            rule=rules.loc[model,pop]
            p=frame[model+"_projected"].to_numpy()[keep]
            for gap in (0,60,120):
                fired=spaced(s,p>rule.threshold,gap)
                groups,stats=d.episodes(s,fired,events,60)
                if not gap and (len(s)!=rule.n or fired.sum()!=rule.alerts):
                    raise ValueError("D.1 replay mismatch")
                if gap:
                    hits=events.searchsorted(s[fired]+60000,"right")-events.searchsorted(s[fired],"right")
                    if hits.sum()!=stats["caught"]:
                        raise ValueError("duplicate event")
                key=dict(month=month,model=model,subset=pop,gap=gap)
                rows.append(dict(**key,threshold=rule.threshold,signals=fired.sum(),
                                 episodes=len(groups),**stats))
                alerts.extend(dict(**key,available_ms=a,probability=b,hit=c)
                              for a,b,c in zip(s[fired],p[fired],truth[keep][fired]))
    return rows,alerts


def aggregate(frame):
    keys=["model","subset","gap"]
    outputs=[]
    for omit in (False,True):
        x=frame[frame.month!=6] if omit else frame
        totals=x.groupby(keys)[["episodes","hours","eligible","caught","false"]].sum()
        totals["recall"]=totals.caught/totals.eligible
        totals["precision"]=1-totals["false"]/totals.episodes
        totals["false_per_hour"]=totals["false"]/totals.hours
        outputs.append(totals.reset_index().assign(no_june=omit))
    return pd.concat(outputs,ignore_index=True)


def matched(frame):
    # Nonoverlapping windows make expected distinct catches linear in sample size.
    x=frame[frame.gap==60].copy()
    x["budget"]=x.groupby(["month","subset"]).episodes.transform("min")
    fraction=x.budget/x.episodes.replace(0,np.nan)
    x["expected_caught"]=x.caught*fraction.fillna(0)
    x["expected_false"]=x["false"]*fraction.fillna(0)
    return x


def save(path,frame):
    tmp=path.with_suffix(".tmp")
    frame.to_csv(tmp,index=False)
    tmp.replace(path)


def main():
    start=time.monotonic()
    cfg=json.loads((SOURCE/"config.json").read_text())
    digest=hashlib.sha256(Path(d.__file__).read_bytes()+Path(d.core.__file__).read_bytes()).hexdigest()
    if digest!=cfg["code"] or not (SOURCE/"complete.json").exists() or cfg["months"]!=MONTHS:
        raise ValueError("incompatible D.1")
    out=d.R/("shock_v12d2_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    spec=dict(source=str(SOURCE),source_code=digest,seed=42,blocks=[3,5,10],replicates=2000,
        months=MONTHS,horizons=list(d.core.H),models=MODELS,features=d.GROUPS,
        gap_seconds=[0,60,120],alert_horizon=60,threads=6,
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    d.atomic(out/"config.json",spec)
    daily,rows,alerts=[],[],[]
    for month in MONTHS:
        prefix=f"2026-{month:02}"
        folder=SOURCE/prefix
        x=pd.read_csv(folder/"daily_errors.csv")
        selected=((x.variant=="projected")&x.model.isin(MODELS))|((x.variant=="original")&(x.model=="Volatility_raw"))
        daily.append(x[selected&x.subset.isin(POPS)].assign(month=month))
        batch,signals=replay(folder,[day for day in cfg["days"] if day.startswith(prefix)],month)
        rows.extend(batch)
        alerts.extend(signals)
        print(prefix,len(signals),flush=True)
    frame=pd.DataFrame(rows)
    save(out/"monthly.csv",frame)
    save(out/"events.csv",aggregate(frame))
    save(out/"matched.csv",matched(frame))
    d.atomic(out/"signals.parquet",d.pl.DataFrame(alerts))
    save(out/"paired.csv",paired(pd.concat(daily)))
    d.atomic(out/"complete.json",dict(seconds=time.monotonic()-start))


if __name__=="__main__":
    main()
