"""Audit D.8 exports and calculate paired uncertainty at UTC-day level."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from early_movement import d,v,T,pl,np,json,pd,uuid,draws,SIDES,CONTROLS


def interval(numer,denom,idx):
    den=denom[idx].sum(1)
    ok=den>0
    return np.quantile(numer[idx].sum(1)[ok]/den[ok],[.025,.975])


def report(root):
    checks=json.loads((root/"complete.json").read_text())["checks"]
    if not all(v.sha(root/name)==val for name,val in checks.items()):
        raise ValueError("changed input")
    def read(name):
        return pd.DataFrame(pl.read_parquet(root/(name+".parquet")).to_dict(as_series=False))
    scores=read("predictions")
    alerts=read("alerts")
    if not np.array_equal(scores.loc[scores.Technical_quiet,T],alerts[T]):
        raise ValueError("signal mismatch")
    if not ((alerts.label.count()==1634) and alerts.label.sum()==822 and alerts[T].is_unique):
        raise ValueError("D.7 mismatch")
    good=alerts.dropna(subset=["move"])
    if not (good.entry_ms>=good[T]+200).all() or not (good.latency_ms<=2000).all():
        raise ValueError("latency")
    spread=(good.entry_spread+good.exit_spread)/2
    for name in SIDES:
        if not np.allclose(good[name+"_net"],good[name+"_gross"]-spread-1):
            raise ValueError("spread accounting")
    metrics=[]
    directions=[]
    budgets=[]
    for omit in (False,True):
        s=scores[scores.month!=6] if omit else scores
        a=alerts[alerts.month!=6] if omit else alerts
        x=s[s.label.notna()].copy()
        models=["Technical",*CONTROLS]
        for name in models:
            x[name+"_loss"]=(x[name]-x.label)**2
        daily=x.groupby("day").agg(n=("label","size"),month=("month","first"))
        idx=draws(daily.month.to_numpy(),5)
        for name in models:
            loss=x.groupby("day")[name+"_loss"].sum().to_numpy()
            delta=loss-x.groupby("day").Technical_loss.sum().to_numpy()
            lo,hi=interval(-delta,daily.n.to_numpy(),idx)
            metrics.append(dict(no_june=omit,model=name,n=len(x),brier=loss.sum()/len(x),
                technical_minus_model=-delta.sum()/len(x),low=lo,high=hi))
        monthly=[]
        for m,g in x.groupby("month"):
            budget=min(int(g[k+"_quiet"].sum()) for k in models)
            for name in models:
                hits=g.loc[g[name+"_quiet"],"label"]
                monthly.append(dict(month=m,model=name,budget=budget,expected=budget*hits.mean(),
                                    caught=hits.sum(),alerts=len(hits)))
        grouped=pd.DataFrame(monthly).groupby("model").sum()
        for name,r in grouped.iterrows():
            budgets.append(dict(model=name,no_june=omit,budget=r.budget,expected=r.expected,
                matched_precision=r.expected/r.budget,precision=r.caught/r.alerts,alerts=r.alerts))
        for name in SIDES:
            valid=a[a.move.notna()]
            nz=valid[valid.move!=0]
            nz_signal=a[a.label.notna()&a.fwd.notna()&(a.fwd!=0)]
            hits=a[a.label==1]
            net=valid[name+"_net"]
            day=valid.groupby("day")[name+"_net"].agg(["sum","size"]).reindex(daily.index,fill_value=0)
            lo,hi=interval(day["sum"].to_numpy(),day["size"].to_numpy(),idx)
            directions.append(dict(no_june=omit,model=name,n=len(valid),nonzero=len(nz),
                entry_accuracy=(nz[name]==np.sign(nz.move)).mean(),
                signal_n=len(nz_signal),signal_accuracy=(nz_signal[name]==np.sign(nz_signal.fwd)).mean(),
                event_accuracy=(hits[name]==hits.side).mean(),
                gross=valid[name+"_gross"].mean(),net=net.mean(),low=lo,high=hi,
                stress=net.mean()-1,positive=(net>0).mean(),median_mfe=valid[name+"_mfe"].median(),
                median_mae=valid[name+"_mae"].median()))
    def group(key):
        return alerts.groupby(key).agg(scored=("label","count"),hits=("label","sum"),
            precision=("label","mean"),median_lead=("lead","median"),
            remaining=("entry_to_onset","median"),net_n=("Forward_net","count"),
            forward_net=("Forward_net","mean"),momentum_net=("Momentum_net","mean"),
            crossing_net=("Crossing_net","mean")).reset_index()
    leads=alerts[alerts.label==1][["lead","runlead","signal_to_onset","entry_to_onset"]]
    out=root/("summary_"+uuid.uuid4().hex)
    out.mkdir()
    tables=dict(monthly=group("month"),economic=group("zone"),benchmarks=pd.DataFrame(metrics),
                budgets=pd.DataFrame(budgets),direction=pd.DataFrame(directions),
                hits=leads.describe(percentiles=[.1,.25,.5,.75,.9]).reset_index())
    for name,table in tables.items():
        d.atomic(out/(name+".csv"),pl.DataFrame(table.to_dict("list")))
    d.atomic(out/"complete.json",dict(script=v.sha(Path(__file__)),unknown=int(alerts.label.isna().sum()),
        rejected=len(alerts)-len(good),average_spread=spread.mean(),avg_latency_ms=good.latency_ms.mean()))
    print(out)


if __name__=="__main__":
    report(Path(sys.argv[1]))
