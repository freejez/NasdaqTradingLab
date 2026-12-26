"""Validate committed D.1 folds and summarize them without refitting models."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","POLARS_MAX_THREADS"):
    os.environ[name]="6"

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

KEY=["model","variant","h","subset"]
H=[5,15,30,60,120,300,600]


def check_month(folder,month):
    if not (folder/"done.json").is_file():
        raise ValueError(f"Incomplete fold {month}")
    start=pd.Timestamp(2026,month,1,tz="UTC").value//10**6
    end=pd.Timestamp(2026,month+1,1,tz="UTC").value//10**6
    folds=pd.read_csv(folder/"folds.csv").set_index("h")
    if sorted(folds.index)!=H:
        raise ValueError("Missing or repeated horizon")
    previous={}
    rows=[]
    for h in H:
        frame=pl.read_parquet(folder/f"predictions_{h}.parquet")
        t=frame["available_ms"].to_numpy()
        y=frame["label"].to_numpy()
        ok=np.isfinite(y)
        if not (np.all(np.diff(t)>0) and start<=t[0]<=t[-1]<end
                and np.array_equal(t+h*1000,frame["label_end_ms"].to_numpy())
                and (t[ok]+h*1000<end).all() and np.isin(y[ok],[0,1]).all()
                and ok.sum()==folds.loc[h,"test"]):
            raise ValueError(f"Bad fold {month}/{h}")
        if previous and (not np.array_equal(t,previous["t"]) or (y<previous["y"]).any()):
            raise ValueError("Misaligned or inconsistent labels")
        projected=sorted(c for c in frame.columns if c.endswith("_projected"))
        if not projected or previous and projected!=previous["cols"]:
            raise ValueError("Inconsistent projection coverage")
        probs=frame[:,3:].to_numpy()
        if not np.all((probs>=0)&(probs<=1)):
            raise ValueError("Invalid probabilities")
        corrected=frame.select(projected).to_numpy()
        if previous and np.any(corrected<previous["corrected"]):
            raise ValueError("Nonmonotone projections")
        previous=dict(t=t,y=y,cols=projected,corrected=corrected)
        rows.append(dict(month=month,h=h,rows=len(t),scored=ok.sum(),positive=y[ok].sum(),
                         forecasts=probs.shape[1],projected=len(projected)))
    return rows


def intervals(daily):
    # Pair observations on the same UTC day, keeping their original row weights.
    rows=[]
    for (h,subset),group in daily.groupby(["h","subset"]):
        matrix=group.pivot(index="day",columns=["model","variant"],values="brier")
        if group.groupby("day").n.nunique().max()!=1:
            raise ValueError("Nonmatching observations")
        weights=group.groupby("day").n.first().reindex(matrix.index)
        for ref in ["Volatility_raw","Technical_raw"]:
            for name in matrix:
                diff=(matrix[name]-matrix[ref,"original"]).dropna()
                n=weights.loc[diff.index].to_numpy()
                draws=np.random.default_rng(42).integers(len(n),size=(1000,len(n)))
                sample=(diff.to_numpy()*n)[draws].sum(1)/n[draws].sum(1)
                lo,hi=np.quantile(sample,[.025,.975])
                rows.append(dict(h=h,subset=subset,model=name[0],variant=name[1],reference=ref,
                                 days=len(n),delta=np.average(diff,weights=n),low=lo,high=hi))
    return pd.DataFrame(rows)


def summarize(root):
    cfg=json.loads((root/"config.json").read_text())
    months=list(range(3,10))
    if cfg["months"]!=months or cfg["horizons"]!=H or not (root/"complete.json").exists():
        raise ValueError("Expected complete seven-month experiment")
    folders=[root/f"2026-{m:02}" for m in months]
    checks=pd.DataFrame([r for m,d in zip(months,folders) for r in check_month(d,m)])

    def load(name):
        return pd.concat([pd.read_csv(d/f"{name}.csv").assign(month=m)
                          for m,d in zip(months,folders)],ignore_index=True)

    scores=load("metrics")
    raw=scores[(scores.model=="Technical_raw")&(scores.variant=="original")&(scores.subset=="all")]
    if not raw.set_index(["month","h"]).n.sort_index().equals(checks.set_index(["month","h"]).scored.sort_index()):
        raise ValueError("Counts differ from predictions")
    for col in ("brier","logloss","ece"):
        scores[col]*=scores.n
    totals=scores.groupby(KEY).agg(months=("month","size"),n=("n","sum"),positive=("positive","sum"),
                                  alerts=("alerts","sum"),brier=("brier","sum"),logloss=("logloss","sum"),
                                  monthly_ece=("ece","sum"),mean_monthly_ap=("ap","mean"))
    for col in ("brier","logloss","monthly_ece"):
        totals[col]/=totals.n
    totals["rate"]=totals.positive/totals.n
    totals["alert_rate"]=totals.alerts/totals.n
    ev=load("event_metrics")
    # Episode counts come from the original exports, avoiding rounding precision ratios.
    episodes=pd.concat([pd.DataFrame(pl.read_parquet(d/"alert_episodes.parquet",columns=KEY+["hit"])
                        .group_by(KEY).agg(pl.len().alias("episodes"),pl.col("hit").sum().alias("hits"))
                        .to_dict(as_series=False)) for d in folders])
    events=ev.groupby(KEY)[["events","eligible","caught","false","hours"]].sum()
    events=events.join(episodes.groupby(KEY)[["episodes","hits"]].sum()).fillna(0)
    if not (events.episodes-events.hits==events["false"]).all():
        raise ValueError("Episode count mismatch")
    events["eligible_recall"]=events.caught/events.eligible
    events["false_per_hour"]=events["false"]/events.hours
    events["episode_precision"]=events.hits/events.episodes
    pairs=intervals(load("daily_errors"))
    consistency=load("consistency").groupby("model")[["n","violations"]].sum()
    consistency["fraction"]=consistency.violations/consistency.n
    tables=dict(checks=checks,scores=totals.reset_index(),events=events.reset_index(),
                comparisons=pairs,consistency=consistency.reset_index())
    dest=root/"summary"
    dest.mkdir()
    for name,table in tables.items():
        path=dest/f"{name}.csv"
        tmp=path.with_suffix(".tmp")
        table.to_csv(tmp,index=False)
        tmp.replace(path)
    print(dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    summarize(parser.parse_args().root)
