"""D.4 fallback when the planned September calibration is too sparse."""
from train_causal_shocks import (d,v,pl,np,json,sys,Path,train,load,freeze,thresholds,
                                 H,MODELS,partitions,T,time,uuid)


def fallback(root):
    cfg=json.loads((root/"config.json").read_text())
    if not all(v.sha(Path(p))==digest for p,digest in cfg["code"].items()):
        raise ValueError("changed training code")
    if (root/"complete.json").exists():
        raise ValueError("already complete")
    for month in cfg["months"]:
        folder=root/f"2026-{month:02}"
        done=json.loads((folder/"done.json").read_text())
        if not all(v.sha(folder/k)==val for k,val in done["checks"].items()):
            raise ValueError("checkpoint")
    z,_=load(Path(cfg["cache"]))
    counts={}
    for h in H:
        y=z[f"y{h}"].to_numpy()
        _,ca=partitions(z[T].to_numpy(),h,10)
        values=y[ca&np.isfinite(y)]
        counts[str(h)]=[int(values.sum()),int(len(values)-values.sum())]
    if min(min(row) for row in counts.values())>=20:
        raise ValueError("fallback unnecessary")
    start=time.monotonic()
    stage=root/("fallback_"+uuid.uuid4().hex)
    stage.mkdir()
    from train_causal_shocks import fit,MEMBERS,joblib
    _,cal=partitions(z[T].to_numpy(),0,9)
    nc=int(cal.sum())
    x=z.filter(pl.col(T)>=d.stamp("2026-08-01"))
    scores={name:[] for name in MODELS}
    for h in H:
        y=z[f"y{h}"].to_numpy()
        tr,ca=partitions(z[T].to_numpy(),h,9)
        tr &= np.isfinite(y)
        ca &= np.isfinite(y)
        if min(y[ca].sum(),ca.sum()-y[ca].sum())<20:
            raise ValueError("insufficient August calibration")
        train_x=z.filter(tr)
        bundle={k:fit(train_x,y[tr],k) for k in MEMBERS}
        raw=[bundle[k].predict_proba(x.select(d.GROUPS[k]).to_numpy())[:,1] for k in MEMBERS]
        iso=d.IsotonicRegression(out_of_bounds="clip").fit(raw[0][:nc][ca[cal]],y[ca])
        bundle["isotonic"]=iso
        scores[MODELS[0]].append(np.mean(raw,axis=0))
        scores[MODELS[1]].append(iso.predict(raw[0]))
        joblib.dump(bundle,stage/f"{h}.joblib",compress=2)
        print(h,flush=True)
    scores={k:d.project(np.column_stack(p)) for k,p in scores.items()}
    ref=pl.read_parquet(root/"2026-09/predictions.parquet")
    if not np.array_equal(ref[T].to_numpy(),x[T].to_numpy()[nc:]):
        raise ValueError("timestamps")
    errors={}
    for k in MODELS:
        expected=ref.select([f"{k}_{h}" for h in H]).to_numpy()
        errors[k]=float(np.max(np.abs(expected-scores[k][nc:])))
        if not np.allclose(expected,scores[k][nc:],atol=1e-12,rtol=0):
            raise ValueError("September mismatch")
    rules=list(thresholds(x,nc,scores))
    freeze(x,scores,rules,stage)
    manifest=json.loads((stage/"manifest.json").read_text())
    manifest.update(training="Dec 2025 through July 2026",calibration="August 2026",
                    source=str(root),fallback="September calibration insufficient",max_error=errors,
                    september_class_counts=counts)
    d.atomic(stage/"manifest.json",manifest)
    d.atomic(stage/"done.json",dict(seconds=time.monotonic()-start,
        checks={p.name:v.sha(p) for p in stage.iterdir()}))
    dest=root/"frozen"
    if not dest.is_dir() or any(dest.iterdir()):
        raise ValueError("expected empty frozen directory")
    for p in stage.iterdir():
        if p.name!="done.json":
            p.rename(dest/p.name)
    (stage/"done.json").rename(dest/"done.json")
    stage.rmdir()
    d.atomic(root/"complete.json",dict(months=cfg["months"],frozen=True,fallback=True,
        script=v.sha(Path(__file__)),manifest=v.sha(dest/"manifest.json")))
    print(errors)


if __name__=="__main__":
    fallback(Path(sys.argv[1]))
