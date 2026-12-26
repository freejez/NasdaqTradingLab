"""Audit D.4 artifacts, aggregate alert outcomes and paired Brier differences."""
from train_causal_shocks import (d,v,pl,pd,json,Path,sys,np,draws,H,T,MODELS,joblib,uuid,PLAN)


def paired(df):
    rows=[]
    for h in H:
        for exclude in (False,True):
            x=df[(df.h==h)&((df.month!=6)| (not exclude))]
            a=x[x.model==MODELS[0]].sort_values("day")
            idx=draws(a.month.to_numpy(),5)
            for name in [*MODELS,"Historical","Volatility"]:
                b=x[x.model==name].sort_values("day")
                if not np.array_equal(a[["day","n"]].values,b[["day","n"]].values):
                    raise ValueError("unpaired")
                for common in ([False,True] if name in MODELS else [False]):
                    n=b["common" if common else "n"].to_numpy()
                    left=b.common_loss if common else a.loss
                    right=b.old_loss if common else b.loss
                    delta=(left.to_numpy()-right.to_numpy())
                    interval=np.quantile(delta[idx].sum(1)/n[idx].sum(1),[.025,.975])
                    rows.append(dict(h=h,no_june=exclude,common_only=common,n=n.sum(),
                        model=name if common else MODELS[0],reference="legacy_"+name if common else name,
                        brier=left.sum()/n.sum(),baseline=right.sum()/n.sum(),delta=delta.sum()/n.sum(),
                        low=interval[0],high=interval[1]))
    return pd.DataFrame(rows)


def run(root):
    if not (root/"complete.json").exists():
        raise ValueError("incomplete")
    config=json.loads((root/"config.json").read_text())
    if config["code"][str(PLAN)]!=v.sha(PLAN):
        raise ValueError("plan mismatch")
    daily=[]
    events=[]
    checks=[]
    for m in range(3,10):
        folder=root/f"2026-{m:02}"
        done=json.loads((folder/"done.json").read_text())
        if not all(v.sha(folder/k)==val for k,val in done["checks"].items()):
            raise ValueError("checksum")
        x=pl.read_parquet(folder/"predictions.parquet")
        t=x[T].to_numpy()
        if not np.all(np.diff(t)>0) or not d.stamp(f"2026-{m:02}-01")<=t[0]<=t[-1]<d.stamp(f"2026-{m+1:02}-01"):
            raise ValueError("timestamps")
        table=pd.read_csv(folder/"daily.csv")
        for model in [*MODELS,"Historical","Volatility"]:
            a=x.select([model+f"_{h}" for h in H]).to_numpy()
            if not (np.all((a>=0)&(a<=1)) and np.all(np.diff(a,axis=1)>=0)):
                raise ValueError("probabilities")
            for j,h in enumerate(H):
                y=x[f"y{h}"].to_numpy()
                if np.any(np.isfinite(y)&(t+1000*h>=d.stamp(f"2026-{m+1:02}-01"))):
                    raise ValueError("unpurged month boundary")
                z=table[(table.h==h)&(table.model==model)]
                if z.n.sum()!=np.isfinite(y).sum() or not np.isclose(np.nansum((a[:,j]-y)**2),z.loss.sum()):
                    raise ValueError("daily loss mismatch")
        rules=pd.read_csv(folder/"events.csv")
        fires=pl.read_parquet(folder/"alerts.parquet")
        for r in rules.itertuples():
            fired=fires[f"{r.model}_{r.subset}_{r.q}"].to_numpy()
            if fired.sum()!=r.alerts+r.unknown or np.any(np.diff(t[fired])<60000):
                raise ValueError("alert count or cadence")
        daily.append(table)
        events.append(rules.assign(month=m))
        checks.append(dict(month=m,rows=len(x),seconds=done["seconds"]))
    frozen=root/"frozen"
    manifest=json.loads((frozen/"manifest.json").read_text())
    for name,value in manifest["sha256"].items():
        if v.sha(frozen/name)!=value:
            raise ValueError(name)
    # September D.2 comparison on the expanded signal population.
    ref=pl.read_parquet("reports/shock_v12d3_fbc4c2e6f6ea4fdc846c3646bbec71ad/2026-09-*.parquet").sort(T)
    if not np.array_equal(x[T].to_numpy(),ref[T].to_numpy()):
        raise ValueError("D.3 population mismatch")
    comparisons=[]
    for name in MODELS:
        for h in H:
            old=x[f"D2_{name}_{h}"].to_numpy()
            if not np.allclose(old,ref[f"{name}_{h}"].to_numpy(),atol=1e-10,rtol=0):
                raise ValueError("frozen prediction mismatch")
            y=x[f"y{h}"].to_numpy()
            comparisons.append(dict(model=name,h=h,old=np.nanmean((old-y)**2),
                new=np.nanmean((x[f"{name}_{h}"].to_numpy()-y)**2)))
    out=root/("summary_"+uuid.uuid4().hex)
    out.mkdir()
    ev=pd.concat(events)
    tables=[]
    for omit in (False,True):
        g=(ev[ev.month!=6] if omit else ev).groupby(["model","subset","q"])[
            ["alerts","unknown","false","eligible","caught","hours"]].sum().reset_index()
        g["precision"]=1-g["false"]/g.alerts
        g["recall"]=g.caught/g.eligible
        g["false_hour"]=g["false"]/g.hours
        tables.append(g.assign(no_june=omit))
    for k,data in dict(events=pd.concat(tables),paired=paired(pd.concat(daily)),
                       september=pd.DataFrame(comparisons),checks=pd.DataFrame(checks)).items():
        d.atomic(out/(k+".csv"),pl.DataFrame(data.to_dict("list")))
    d.atomic(out/"complete.json",dict(script=v.sha(Path(__file__))))
    print(out)


if __name__=="__main__":
    run(Path(sys.argv[1]))
