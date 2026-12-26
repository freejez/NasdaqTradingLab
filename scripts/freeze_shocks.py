"""Freeze September research candidates only after reproducing D.1 outputs."""
from shock_robustness import d, SOURCE, np, pd, Path, json, hashlib, sys, time
import joblib


def fit(x,y,name):
    if name=="LogTechnical":
        model=d.make_pipeline(d.SimpleImputer(strategy="median",keep_empty_features=True),
                              d.StandardScaler(),d.LogisticRegression(max_iter=500))
    else:
        model=d.HistGradientBoostingClassifier(max_iter=40,max_leaf_nodes=15,min_samples_leaf=100,
                                              early_stopping=False,random_state=42)
    return model.fit(x.select(d.GROUPS[name]).to_numpy(),y)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(root):
    start=time.monotonic()
    if not (root/"complete.json").exists() or json.loads((root/"config.json").read_text())["source"]!=str(SOURCE):
        raise ValueError("Expected complete D.2 analysis")
    dest=root/"frozen"
    dest.mkdir()
    folder=SOURCE/"2026-09"
    cfg=json.loads((SOURCE/"config.json").read_text())
    dates=cfg["days"]
    z=d.pl.concat([d.day(d.MARKET/(day+".parquet"))[0] for day in dates],how="vertical_relaxed")
    t=z[d.T].to_numpy()
    names=["LogTechnical","Technical","Temporal"]
    candidates={"Ensemble_raw":[],"LogTechnical_isotonic":[]}
    expected={name:[] for name in candidates}
    checks={}
    for h in d.core.H:
        train,cal,test=d.split(t,h,9)
        y=z[f"shock_{h}s"].to_numpy()
        train &= np.isfinite(y)
        cal &= np.isfinite(y)
        v=z.filter(t>=d.stamp("2026-09-01"))
        a=z.filter(cal)
        b=z.filter(train)
        bundle={name:fit(b,y[train],name) for name in names}
        def predict(name,data):
            return bundle[name].predict_proba(data.select(d.GROUPS[name]).to_numpy())[:,1]
        bundle["isotonic"]=d.IsotonicRegression(out_of_bounds="clip").fit(predict("LogTechnical",a),y[cal])
        tmp=dest/f"{h}.tmp"
        joblib.dump(bundle,tmp,compress=2)
        bundle=joblib.load(tmp)
        preds=d.pl.read_parquet(folder/f"predictions_{h}.parquet")
        if not np.array_equal(v[d.T].to_numpy(),preds[d.T].to_numpy()):
            raise ValueError("September mismatch")
        candidates["Ensemble_raw"].append(np.mean([predict(n,v) for n in names],axis=0))
        candidates["LogTechnical_isotonic"].append(bundle["isotonic"].predict(predict("LogTechnical",v)))
        for key in expected:
            expected[key].append(preds[key+"_projected"].to_numpy())
        path=dest/f"{h}.joblib"
        tmp.replace(path)
        checks[path.name]=digest(path)
        print(h,flush=True)
    errors={}
    for key,values in candidates.items():
        delta=d.project(np.column_stack(values))-np.column_stack(expected[key])
        errors[key]=float(np.max(np.abs(delta)))
        if not np.isfinite(delta).all() or errors[key]>1e-10:
            raise ValueError(errors)
    x=pd.read_csv(folder/"metrics.csv",float_precision="round_trip")
    rules=x[(x.h==60)&(x.variant=="projected")&x.model.isin(candidates)&x.subset.isin(["all","early","strong"])]
    if len(rules)!=6 or not np.isfinite(rules.threshold).all():
        raise ValueError("missing thresholds")
    d.atomic(dest/"manifest.json",dict(source=str(SOURCE),source_config=digest(SOURCE/"config.json"),
        versions=cfg["versions"],training="Dec 2025 through July 2026",calibration="August 2026",
        features={n:d.GROUPS[n] for n in names},sha256=checks,seconds=time.monotonic()-start,
        max_error=errors,horizons=list(d.core.H),projection="D.1 equal-weight isotonic across horizons",
        primary="Ensemble_raw",members=names,comparator="LogTechnical_isotonic",
        primary_population="all",exploratory=["early","strong"],horizon=60,
        operator=">",cooldown_seconds=60,thresholds=rules[["model","subset","threshold"]].to_dict("records"),
        purpose="research only; no reserved data authorization"))
    print(errors)


if __name__=="__main__":
    freeze(Path(sys.argv[1]))
