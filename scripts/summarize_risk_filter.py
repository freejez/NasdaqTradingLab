"""D.10 matched diagnostics and daily exposure standardization."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import risk_filter as rf
from risk_filter import d,v,T,pl,pd,np,json,uuid,save,draws,FILTERS


def tail_loss(net,w):
    """Mean loss in worst 5%, including fractional weight on the cutoff."""
    order=np.argsort(net)
    x=net[order]
    mass=w[order]
    budget=mass.sum()*.05
    taken=np.clip(budget-(np.cumsum(mass)-mass),0,mass)
    return -np.dot(taken,x)/budget


def weights(g):
    counts=(~g[FILTERS]).groupby(g.day).sum()
    target=counts.min(axis=1)
    rates=counts.rdiv(target,axis=0).fillna(0.)
    w=(~g[FILTERS])*rates.loc[g.day].set_axis(g.index)
    if not np.allclose(w.groupby(g.day).sum().to_numpy(),target.to_numpy()[:,None]):
        raise ValueError("unbalanced exposure")
    return w,target


def outcomes(z,reverse=False):
    x=z.copy()
    long=(x.Momentum>0)^reverse
    x["net"]=np.where(long,x.L60,x.S60)
    x["mae"]=np.where(long,x.long_mae,x.short_mae)
    for k in (10,20,40):
        x[f"stop{k}"]=(x.mae>=k).astype(float)
    x["widen1"]=(x.widen>=1-1e-9).astype(float)
    return x


MEASURES=["net","mae","stop10","stop20","stop40","origin_spread","peak","widen","widen1","ticks_s","gap_ms"]


def blocks(calendar):
    ix=draws(calendar.to_numpy(),5,10000)
    counts=np.zeros((len(ix),len(calendar)))
    np.add.at(counts,(np.arange(len(ix))[:,None],ix),1)
    return counts


def contrast(a,b,den,boot):
    delta=a-b
    n=boot@den
    sample=(boot@delta)[n>0]/n[n>0,None]
    lo,hi=np.quantile(sample,[.025,.975],axis=0)
    return [dict(metric=k,delta=delta[:,j].sum()/den.sum(),low=lo[j],high=hi[j])
            for j,k in enumerate(MEASURES)]


def matched(z):
    alerts=z[z.Technical_quiet&(z.control>=0)].copy()
    controls=z.set_index(T).loc[alerts.control].reset_index()
    alerts=alerts.reset_index(drop=True)
    if not controls[T].is_unique or controls.Technical.any() or not (
            (alerts.day==controls.day)&(alerts.Momentum==controls.Momentum)&
            (alerts.session==controls.session)&(alerts[T]-controls[T]).between(62000,1800000)&
            (np.log(alerts.past_rv_60s/controls.past_rv_60s).abs()<=np.log(1.10))).all():
        raise ValueError("invalid match")
    ok=alerts.L60.notna()&controls.L60.notna()
    return alerts[ok],controls[ok]


def summarize(root):
    cfg=json.loads((root/"config.json").read_text())
    if cfg["plan"]!=v.sha(rf.PLAN) or v.sha(root/"paths.parquet")!=json.loads((root/"complete.json").read_text())["sha"]:
        raise ValueError("input mismatch")
    z=pd.DataFrame(pl.read_parquet(root/"paths.parquet").to_dict(as_series=False))
    if z[T].duplicated().any() or z[T].max()>=d.stamp("2026-10-01"):
        raise ValueError("unexpected grid")
    base=z[z.baseline]
    if (base[T].diff()<62000).any():
        raise ValueError("overlap")
    ready=base[base.L60.notna()]
    w,target=weights(ready)
    results,comparisons,pairs,byday,groups=[],[],[],[],[]
    for side in ["Momentum","Reverse"]:
        full=outcomes(z,side=="Reverse")
        alerts,controls=matched(full)
        for omit in (False,True):
            cal=z.groupby("day").month.first()
            if omit:
                cal=cal[cal!=6]
            boot=blocks(cal)
            key=dict(side=side,no_june=omit)
            x=full.loc[ready.index]
            x=x[x.day.isin(cal.index)]
            tw=w.loc[x.index]
            sums={}
            mass=target.reindex(cal.index,fill_value=0).to_numpy()
            for rule in FILTERS:
                active=x[~x[rule]]
                skipped=x[x[rule]]
                weight=tw[rule].to_numpy()
                weighted=x[MEASURES].mul(weight,axis=0)
                table=weighted.groupby(x.day).sum().reindex(cal.index,fill_value=0)
                sums[rule]=table.to_numpy()
                stats=dict(**key,rule=rule,n=len(x),retained=len(active),skipped=len(skipped),
                    exposure=int(mass.sum()),missed_gains=skipped.net.clip(lower=0).sum(),
                    avoided_losses=-skipped.net.clip(upper=0).sum(),missed_wins=int((skipped.net>0).sum()),
                    skipped_net=skipped.net.mean(),native_net=active.net.mean(),native_stop20=active.stop20.mean(),
                    es95=tail_loss(x.net.to_numpy(),weight))
                results.append({**stats,**(table.sum()/mass.sum()).to_dict()})
                if not omit:
                    byday.append(table.assign(day=cal.index,month=cal.values,weight=mass,
                                              rule=rule,side=side).reset_index(drop=True))
            for rule in FILTERS:
                if rule!="Technical":
                    comparisons.extend(dict(**key,reference=rule,**r) for r in
                        contrast(sums["Technical"],sums[rule],mass,boot))
            a=alerts[alerts.day.isin(cal.index)]
            b=controls.loc[a.index]
            daily=lambda f:f.groupby("day")[MEASURES].sum().reindex(cal.index,fill_value=0).to_numpy()
            den=a.groupby("day").size().reindex(cal.index,fill_value=0).to_numpy()
            for r in contrast(daily(a),daily(b),den,boot):
                k=r["metric"]
                pairs.append(dict(**key,n=len(a),alert=a[k].mean(),control=b[k].mean(),**r))
        for cohort,frame in [("Candidates",full[full.baseline]),("Alerts",full[full.Technical_quiet]),
                             ("Skipped",full[full.baseline&full.Technical])]:
            frame=frame[frame.L60.notna()]
            for dim in ("zone","month","overall"):
                for value,g in frame.assign(overall="all").groupby(dim):
                    groups.append(dict(side=side,cohort=cohort,dimension=dim,group=str(value),
                                       n=len(g),es95=tail_loss(g.net.to_numpy(),np.ones(len(g))),
                                       **g[MEASURES].mean().to_dict()))
    out=root/("summary_"+uuid.uuid4().hex)
    out.mkdir()
    for name,rows in [("filters",results),("matched",pairs),("contrasts",comparisons),("groups",groups)]:
        save(out,name+".csv",pd.DataFrame(rows))
    save(out,"daily_weighted_sums.csv",pd.concat(byday,ignore_index=True))
    d.atomic(out/"complete.json",dict(script=v.sha(Path(__file__)),baseline=len(base),usable=len(ready),
        alerts=int(z.Technical_quiet.sum()),pairs=len(alerts),equal_count=int(target.sum())))
    print(out)


if __name__=="__main__":
    summarize(Path(sys.argv[1]))
