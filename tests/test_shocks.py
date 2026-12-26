import numpy as np
import polars as pl
import pytest
from scripts.train_shocks import (join,T,split,stamp,episodes,calibrate,score,project,
    checkpoint,fold,F,C,B,GROUPS)

def test_grid():
    a=stamp("2026-03-01")
    g=pl.DataFrame({T:[a+1000],"x":[2]})
    assert join(pl.DataFrame({T:[a]}),g)["x"][0] is None
    with pytest.raises(ValueError):
        join(pl.DataFrame({T:[a//1000]}),g)
    assert all(not set(cols)&{"shock_60s","rv_60s","label_end_ms"} for cols in GROUPS.values())
    assert split(np.array([a-61000,a-60000,a]),60,3)[1].tolist()==[True,False,False]

def test_rare():
    y=np.zeros(10)
    assert score(y,y,y>0,0)[0]["auc"] is None
    assert len(list(calibrate(y,y)))==1
    assert np.allclose(project(np.array([[.4,.1,.6]])),[[.25,.25,.6]])
    rows,r=episodes(np.array([0,5000,20000]),np.ones(3,bool),np.array([5000,10000,50000]),5)
    assert len(rows)==2 and r["caught"]==2 and r["false"]==1

def test_resume(tmp_path):
    p=tmp_path/"run"
    checkpoint(p,{},False)
    checkpoint(p,{},True)
    with pytest.raises(ValueError):
        checkpoint(p,{"a":1},True)
    assert not list(p.glob("*.tmp"))

def test_pipeline(tmp_path):
    rng=np.random.default_rng(42)
    t=np.concatenate([stamp(f"2026-0{i}-05")+np.arange(300)*1000 for i in [1,2,3]])
    e=t[::40]
    z=pl.DataFrame({T:t,**{c:rng.normal(size=len(t)) for c in F+C+B},
        **{f"shock_{h}s":(e.searchsorted(t+h*1000,"right")>e.searchsorted(t,"right")).astype(float) for h in [5,15,30,60,120,300,600]}})
    fold(z,e,3,[5,15,30,60,120,300,600],tmp_path)
    a,b,*rest=[pl.read_parquet(tmp_path/f"predictions_{h}.parquet") for h in [5,15,30,60,120,300,600]]
    assert len(a)==300 and (a["Past_platt_projected"]<=b["Past_platt_projected"]).all()
    assert (tmp_path/"done.json").exists()

def test_projection_endpoints():
    p=np.array([[.4,.7,.9,1.,1.,1.,1.],[1.,0.,1.,0.,1.,0.,1.]])
    out=project(p)
    assert np.all((0<=out)&(out<=1)) and np.all(np.diff(out,axis=1)>=0)
    assert np.allclose(out[1],[.5]*6+[1.])
