"""Audit D.11 outcomes, exact daily budgets and paired comparisons."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import adaptive_risk as study
from adaptive_risk import T,d,v,pl,pd,np,json,uuid,save,GROUPS,TARGETS,K
from summarize_risk_filter import tail_loss,blocks

PAIRS=[("HGB","RV60"),("EWMA","RV60"),("Vol","RV60"),("Session","Vol"),
       ("Liquidity","Session"),("Logistic","Liquidity"),("HGB","Logistic"),
       ("CalendarProxy","HGB"),("HGB","Random")]


def audit(df):
    t=df[T].to_numpy()
    if np.any(np.diff(t)<62000) or t[0]<d.stamp("2026-03-01") or t[-1]>=d.stamp("2026-10-01"):
        raise ValueError("outside grid")
    if not np.array_equal(df.pos,df.groupby("day").cumcount()%K):
        raise ValueError("grid index")
    if not (df.groupby("block").day.nunique()==1).all():
        raise ValueError("cross-day block")
    full=df.groupby("block").pos.transform("size")==K
    cols=["Random"]+[f"{y}_{k}_skip" for y in TARGETS for k in GROUPS]
    if not (df.loc[full].groupby("block")[cols].sum()==1).all().all():
        raise ValueError("unequal budget")
    valid=df.net.notna()
    if not df[TARGETS].notna().eq(valid,axis=0).all().all():
        raise ValueError("outcome mask")
    if not (df.loc[valid,"end60"]-df.loc[valid,T]).between(60200,62000).all():
        raise ValueError("label end")
    for target in TARGETS:
        probabilities=df[[target+"_"+name for name in [*GROUPS,"Prior"]]].to_numpy()
        if not np.all((probabilities>=0)&(probabilities<=1)):
            raise ValueError("probability")
        if not df.loc[valid,target].isin([0,1]).all():
            raise ValueError("nonbinary")
    exact=full&(df.groupby("block").net.transform("count")==K)
    return valid,full,exact


def ci(diff,n,w):
    den=w@n
    vals=(w@diff)[den>0]/den[den>0]
    return np.quantile(vals,[.025,.975])


def run(root):
    cfg=json.loads((root/"config.json").read_text())
    if not (root/"complete.json").exists() or cfg["protocol"]!=v.sha(study.PLAN):
        raise ValueError("incomplete or changed plan")
    parts=[]
    for month in range(3,10):
        folder=root/f"2026-{month:02}"
        hashes=json.loads((folder/"done.json").read_text())["checks"]
        if not all(v.sha(folder/k)==val for k,val in hashes.items()):
            raise ValueError("integrity")
        x=pd.DataFrame(pl.read_parquet(folder/"predictions.parquet").to_dict(as_series=False))
        if not (x.month==month).all() or x.end60.max()>=d.stamp(f"2026-{month+1:02}-01"):
            raise ValueError("monthly boundary")
        parts.append(x)
    df=pd.concat(parts,ignore_index=True)
    original=pl.read_parquet(study.OLD/"paths.parquet").filter(pl.col("baseline")).sort(T)
    if not np.array_equal(df[T],original[T].to_numpy()) or not np.array_equal(df.end60,original["end60"].to_numpy()):
        raise ValueError("D.10 entry and horizon mismatch")
    valid,full,exact=audit(df)
    metrics,contrasts,regimes,daily=[],[],[],[]
    for omit in (False,True):
        current=(df.month!=6) if omit else pd.Series(True,index=df.index)
        cal=df[current].groupby("day").month.first()
        w=blocks(cal)
        vmask=valid&current
        fixed=exact&current
        aggregate=lambda x:x.groupby(df.day).sum().reindex(cal.index,fill_value=0).to_numpy()
        n=aggregate(vmask)
        count=aggregate(fixed)*(K-1)/K
        for target in TARGETS:
            y=df[target]
            outputs={}
            for name in ["Random",*GROUPS]:
                p=df[target+"_"+("Prior" if name=="Random" else name)]
                veto=df["Random" if name=="Random" else target+"_"+name+"_skip"]
                keep=fixed&~veto
                removed=fixed&veto
                if int(keep.sum())!=round(count.sum()):
                    raise ValueError("count mismatch")
                cost=df.net[keep]
                loss=(p-y)**2
                logloss=-(y*np.log(p.clip(1e-12,1))+(1-y)*np.log((1-p).clip(1e-12,1)))
                series={"brier":aggregate(loss.where(vmask,0)),
                        "risk":aggregate(y.where(keep,0)),"net":aggregate(df.net.where(keep,0))}
                outputs[name]=series
                metrics.append(dict(no_june=omit,target=target,model=name,n=int(n.sum()),
                    prevalence=y[vmask].mean(),forecast=p[vmask].mean(),brier=loss[vmask].mean(),
                    logloss=logloss[vmask].mean(),kept=int(keep.sum()),excluded=int(removed.sum()),
                    forced=int((removed&(df.pos==K-1)).sum()),risk=y[keep].mean(),
                    veto_rate=y[removed].mean(),net=cost.mean(),es95=tail_loss(cost.to_numpy(),np.ones(len(cost))),
                    lost_gains=df.net[removed].clip(lower=0).sum(),avoided_losses=-df.net[removed].clip(upper=0).sum(),
                    partial_risk=y[vmask&full&~veto].mean(),partial_n=int((vmask&full&~veto).sum())))
                if not omit:
                    daily.append(pd.DataFrame(dict(day=cal.index,month=cal.values,target=target,model=name,
                        scored=n,retained=count,**series)))
                    for key in ["session","regime","zone","month"]:
                        g=pd.DataFrame(dict(group=df[key].astype(str),obs=y.where(vmask),prob=p.where(vmask),
                            error=loss.where(vmask),retained=y.where(keep)))
                        sums=g.groupby("group").agg(n=("obs","count"),rate=("obs","mean"),
                            forecast=("prob","mean"),brier=("error","mean"),
                            kept=("retained","count"),risk=("retained","mean"))
                        regimes.append(sums.reset_index().assign(target=target,model=name,dimension=key))
            for a,b in PAIRS:
                for key in outputs[a]:
                    diff=outputs[a][key]-outputs[b][key]
                    den=n if key=="brier" else count
                    lo,hi=ci(diff,den,w)
                    contrasts.append(dict(no_june=omit,target=target,model=a,ref=b,metric=key,
                        delta=diff.sum()/den.sum(),low=lo,high=hi))
    out=root/("summary_"+uuid.uuid4().hex)
    out.mkdir()
    for name,table in dict(metrics=pd.DataFrame(metrics),contrasts=pd.DataFrame(contrasts),
                           regimes=pd.concat(regimes),daily_sums=pd.concat(daily)).items():
        save(out,name+".csv",table)
    d.atomic(out/"complete.json",dict(code=v.sha(Path(__file__)),n=len(df),valid=int(valid.sum()),
        full=int(full.sum()),exact=int(exact.sum()),days=df.day.nunique(),blocks=int(exact.sum()//K)))
    print(out)


if __name__=="__main__":
    run(Path(sys.argv[1]))
