"""Audit first-onset forecasts and summarize paired errors and matched budgets."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train_first_onsets import d,v,T,pl,np,json,pd,uuid,LEVELS,GROUPS
from shock_robustness import draws

MODELS=["Prior",*GROUPS,"Conditional"]
PAIRS=[("Motion","Distance"),("Technical","Motion"),("Technical","Distance"),
       ("CalendarProxy","Technical"),("Conditional","Technical"),("Technical","Prior")]


def matched(alerts):
    a=alerts.copy()
    a["budget"]=a.groupby(["month","level","subset"]).alerts.transform("min")
    a["expected"]=a.caught*a.budget/a.alerts.replace(0,np.nan)
    a["expected"]=a.expected.fillna(0)
    g=a.groupby(["level","subset","model"])[["alerts","caught","eligible","total","before25",
        "censored","unknown","budget","expected"]].sum().reset_index()
    g["precision"]=g.caught/g.alerts
    g["recall"]=g.caught/g.eligible
    g["matched_precision"]=g.expected/g.budget
    return g


def summarize(root):
    if not (root/"complete.json").exists():
        raise ValueError("unfinished")
    daily=[]
    rules=[]
    groups=[]
    for month in range(3,10):
        folder=root/f"2026-{month:02}"
        check=json.loads((folder/"done.json").read_text())["checks"]
        if not all(v.sha(folder/k)==val for k,val in check.items()):
            raise ValueError("checksum")
        a=pd.read_csv(folder/"alerts.csv")
        rules.append(a)
        for h in LEVELS:
            frame=pl.read_parquet(folder/f"predictions_{h}.parquet")
            t=frame[T].to_numpy()
            y=frame["label"].to_numpy()
            ok=np.isfinite(y)
            end=d.stamp(f"2026-{month+1:02}-01")
            if not (np.all(np.diff(t)>0) and t[0]>=d.stamp(folder.name+"-01") and t[-1]<end
                    and (t[ok]+60000<end).all() and np.isin(y[ok],[0,1]).all()):
                raise ValueError("timestamp or label")
            probs=frame.select(MODELS).to_numpy()
            if not np.all((probs>=0)&(probs<=1)):
                raise ValueError("probabilities")
            for r in a[a.level==h].itertuples():
                f=frame[r.model+"_"+r.subset].to_numpy()
                if f.sum()!=r.alerts+r.unknown or np.any(np.diff(t[f])<60000) or y[f&ok].sum()!=r.caught:
                    raise ValueError("alerts")
            for pop in ("all","quiet"):
                keep=ok if pop=="all" else ok&frame["quiet"].to_numpy()
                days=t//86400000
                err=(probs-y[:,None])**2
                for day in np.unique(days[keep]):
                    idx=keep&(days==day)
                    daily.append(dict(level=h,month=month,day=day,subset=pop,n=idx.sum(),positive=y[idx].sum(),
                                      **dict(zip(MODELS,err[idx].sum(0)))))
                for dim in ("zone","session","regime"):
                    zone=frame[dim].to_numpy()
                    for value in np.unique(zone[keep]):
                        idx=keep&(zone==value)
                        for j,name in enumerate(MODELS):
                            groups.append(dict(level=h,month=month,subset=pop,dimension=dim,group=str(value),
                                model=name,n=idx.sum(),positive=y[idx].sum(),forecast=probs[idx,j].sum(),
                                loss=err[idx,j].sum()))
    df=pd.DataFrame(daily)
    by=pd.DataFrame(groups)
    totals=by.groupby(["level","subset","dimension","group","model"])[["n","positive","forecast","loss"]].sum().reset_index()
    for c in ["positive","forecast","loss"]:
        totals[c+"_mean"]=totals[c]/totals.n
    rows=[]
    budgets=[]
    for omit in (False,True):
        x=pd.concat(rules)
        budgets.append(matched(x[x.month!=6] if omit else x).assign(no_june=omit))
        for (h,pop),g in (df[df.month!=6] if omit else df).groupby(["level","subset"]):
            idx=draws(g.month.to_numpy(),5)
            n=g.n.to_numpy()
            for model,ref in PAIRS:
                diff=(g[model]-g[ref]).to_numpy()
                lo,hi=np.quantile(diff[idx].sum(1)/n[idx].sum(1),[.025,.975])
                rows.append(dict(level=h,subset=pop,no_june=omit,model=model,reference=ref,
                    n=n.sum(),positive=g.positive.sum(),brier=g[model].sum()/n.sum(),
                    baseline=g[ref].sum()/n.sum(),delta=diff.sum()/n.sum(),low=lo,high=hi))
    out=root/("summary_"+uuid.uuid4().hex)
    out.mkdir()
    for name,g in dict(paired=pd.DataFrame(rows),alerts=pd.concat(budgets),daily=df,
                       calibration=totals,monthly_calibration=by).items():
        d.atomic(out/(name+".csv"),pl.DataFrame(g.to_dict("list")))
    d.atomic(out/"complete.json",dict(script=v.sha(Path(__file__)),folds=21))
    print(out)


if __name__=="__main__":
    summarize(Path(sys.argv[1]))
