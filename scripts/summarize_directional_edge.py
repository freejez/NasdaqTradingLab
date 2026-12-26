"""D.9 paired quote outcomes and simultaneous intervals."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import directional_edge as de
from directional_edge import T,pl,pd,np,json,uuid,v,d,H,RULES,DELAYS,draws,save


def outcomes(q,h,side):
    return np.where(side==0,0.,np.where(side>0,q[f"L{h}"],q[f"S{h}"]))


def policies(s,q):
    net={}
    sides={}
    adaptive=np.zeros(len(s))
    active=np.zeros(len(s))
    for h in H:
        for rule in RULES:
            name=f"{rule}_{h}"
            k=name.replace("_","") if rule in ("Direct","Selective") else rule
            side=s[k].to_numpy()
            if not np.isin(side,[-1,0,1]).all():
                raise ValueError(k)
            sides[name]=side
            net[name]=outcomes(q,h,side)
            if rule=="Selective":
                mask=s.adaptive_h==h
                active[mask]=side[mask]
                adaptive[mask]=net[name][mask]
    net["Adaptive"]=adaptive
    sides["Adaptive"]=active
    return pd.DataFrame(net),pd.DataFrame(sides)


def bootstrap(values,days,calendar):
    summed=values.groupby(days).sum().reindex(calendar,fill_value=0)
    n=days.value_counts().reindex(calendar,fill_value=0).to_numpy()
    month=pd.to_datetime(calendar,unit="D",utc=True).month.to_numpy()
    idx=draws(month,5,10000)
    weights=np.zeros((len(idx),len(calendar)))
    np.add.at(weights,(np.arange(len(idx))[:,None],idx),1)
    reps=(weights@summed.to_numpy())/(weights@n)[:,None]
    mu=values.mean().to_numpy()
    se=reps.std(0,ddof=1)
    standardized=np.divide(reps-mu,se,out=np.zeros_like(reps),where=se>1e-12)
    cutoff=np.quantile(np.abs(standardized).max(1),.95)
    return reps,mu-cutoff*se,mu+cutoff*se,cutoff


def run(root):
    checks=json.loads((root/"complete.json").read_text())["hashes"]
    if not all(v.sha(root/name)==digest for name,digest in checks.items()):
        raise ValueError("integrity")
    if json.loads((root/"config.json").read_text())["plan"]!=v.sha(de.PLAN):
        raise ValueError("protocol")
    def load(name):
        return pd.DataFrame(pl.read_parquet(root/name).to_dict(as_series=False))
    s=load("signals.parquet")
    frames={lag:load(f"quotes_{lag}.parquet") for lag in DELAYS}
    q=frames[200]
    calendar=np.array([d.stamp(day)//86400000 for day in json.loads(
        (de.prev.DATA/"config.json").read_text())["days"] if "2026-03-01"<=day<"2026-10-01"])
    valid={}
    net={}
    for lag,x in frames.items():
        if not np.array_equal(x[T],s[T]):
            raise ValueError("misaligned")
        ok=x[[f"{k}{h}" for k in ("L","S") for h in H]].notna().all(axis=1)
        if not (x.entry[ok]-s[T][ok]).between(lag,2000).all():
            raise ValueError("entry timing")
        for h in H:
            if not np.allclose((x[f"L{h}"]+x[f"S{h}"])[ok],-2*(1+x[f"spread{h}"][ok])):
                raise ValueError("costs")
        valid[lag]=ok
        net[lag],sides=policies(s,x)
    ok=valid[200]
    paired=valid[200]&valid[500]&valid[1000]
    base=net[200][ok]
    reps,lower,upper,cutoff=bootstrap(base,s.day[ok],calendar)
    archive=pl.read_parquet(de.SOURCE/"alerts.parquet")
    for rule in de.old.SIDES:
        if not np.allclose(net[200][rule+"_60"],archive[rule+"_net"].to_numpy(),equal_nan=True):
            raise ValueError("D.8 replication")
    rows=[]
    for j,k in enumerate(base.columns):
        trades=ok&(sides[k]!=0)
        values=net[200][k][trades]
        stats=dict(policy=k,n=len(base),trades=len(values),abstain=int(ok.sum()-trades.sum()),
            net=base[k].mean(),per_trade=values.mean(),win=(values>0).mean(),
            low=lower[j],high=upper[j],without_june=base.loc[s.month[ok]!=6,k].mean(),
            stressed=base[k].mean()-trades.sum()/len(base))
        for lag in DELAYS:
            stats[f"paired_{lag}"]=net[lag].loc[paired,k].mean()
        if k!="Adaptive":
            rule,h=k.split("_")
            sign=sides[k][trades]
            a=q.loc[trades,"up"+h]
            b=q.loc[trades,"down"+h]
            if len(sign):
                stats.update(gross=(values+1+q.loc[trades,"spread"+h]).mean(),
                    mfe50=np.median(np.where(sign>0,a,b)),mae50=np.median(np.where(sign>0,b,a)))
            ref=base.columns.get_loc("Momentum_"+h)
            stats["vs_momentum"]=stats["net"]-base.iloc[:,ref].mean()
            stats["diff_low"],stats["diff_high"]=np.quantile(reps[:,j]-reps[:,ref],[.025,.975])
        stats["passes"]=bool(lower[j]>0 and min(stats["stressed"],stats["without_june"],
            stats["paired_500"],stats["paired_1000"])>0)
        rows.append(stats)
    curve=[]
    for sec in range(1,61):
        for rule in ["Momentum","Reverse","Forward","Crossing"]:
            value=outcomes(q,sec,s[rule].to_numpy())[ok]
            curve.append(dict(second=sec,rule=rule,n=int(np.isfinite(value).sum()),
                              mean=np.nanmean(value),median=np.nanmedian(value)))
    out=root/("summary_"+uuid.uuid4().hex)
    out.mkdir()
    save(out,"policies.csv",pd.DataFrame(rows))
    save(out,"trajectory.csv",pd.DataFrame(curve))
    save(out,"per_alert.parquet",pd.concat([s[[T,"day","month","zone"]][ok],base],axis=1))
    for key in ["month","zone","day"]:
        group=base.groupby(s[key][ok])
        save(out,key+".csv",group.mean().assign(n=group.size()).reset_index())
    d.atomic(out/"complete.json",dict(script=v.sha(Path(__file__)),common=int(ok.sum()),paired=int(paired.sum()),
        days=len(calendar),cutoff=float(cutoff),policies=len(rows),passed=sum(r["passes"] for r in rows)))
    print(out)


if __name__=="__main__":
    run(Path(sys.argv[1]))
