import numpy as np
import pytest
from scripts.train_causal_shocks import build,partitions,thresholds,d,pl,MODELS,H,train


def test_boundaries():
    with pytest.raises(ValueError):
        build.path_for("2026-10-01")
    with pytest.raises(ValueError):
        build.path_for("2026-12-01")
    end=d.stamp("2026-10-01")
    _,ca=partitions(end+np.array([-61000,-60000,0]),60,10)
    assert ca.tolist()==[True,False,False]


def test_dense_window():
    grid=np.arange(20)*1000
    y=build.targets(grid,grid,(grid>=10000).astype(int),np.array([5000]),5)
    assert y[0]==1 and np.isnan(y[5]) and y[10]==0 and np.isnan(y[-1])


def test_synthetic(tmp_path):
    rng=np.random.default_rng(42)
    t=np.concatenate([d.stamp(f"2026-0{i}-05")+np.arange(320)*1000 for i in [1,2,3]])
    z=pl.DataFrame({d.T:t,**{k:rng.normal(size=len(t)) for k in d.F},
        **{f"y{h}":(np.arange(len(t))%4==0).astype(float) for h in H}})
    x,nc,p=train(z,3,tmp_path)
    assert nc==320 and np.all(np.diff(p[MODELS[0]],axis=1)>=0)
    rules=list(thresholds(x,nc,p))
    for k in MODELS:
        p[k][nc:]=1
    assert rules==list(thresholds(x,nc,p))
    assert len(rules)==18

def test_purge_exact_month_end():
    from scripts.train_causal_shocks import purge_end
    end=d.stamp("2026-08-01")
    frame=pl.DataFrame({d.T:[end-16000,end-15000],**{f"y{h}":[1.,1.] for h in H}})
    y=purge_end(frame,7)
    assert y["y15"][0]==1 and np.isnan(y["y15"][1]) and y["y5"][1]==1

