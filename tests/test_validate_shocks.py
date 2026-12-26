import numpy as np
import pandas as pd
import polars as pl
from scripts.validate_shocks import past, exposure, session, decision, evaluate, NAMES, T


def test_strict_past():
    t=np.arange(700)*1000
    b=np.arange(700,dtype=float)+10
    s=np.array([650000])
    a=past(t,b,b+1,s)
    b[650:]=1e6
    c=past(t[:650],b[:650],b[:650]+1,s)
    assert np.isclose(a["past_rv_60s"],np.sqrt(60))
    for k in a:
        assert np.allclose(a[k],c[k])


def test_midnight_and_exposure():
    assert session(pl.DataFrame({T:[0,86399000,86400000]}),0)[T].to_list()==[0,86399000]
    t=np.arange(130)*1000
    seg=(t>=65000).astype(int)
    starts=exposure(t,seg)
    assert starts.tolist()==list(t[:5])+list(t[65:70])


def test_missing_followup():
    grid=np.arange(100)*1000
    pred={T:np.array([1000,90000])}
    for model in NAMES:
        pred[model+"_60"]=np.array([.5,.9])
        pred[model+"_fire"]=np.array([True,True])
    x=evaluate(pred,grid,grid==61000,np.zeros(len(grid)))
    assert x["eligible"]==1 and x["scored"]==1 and np.isnan(pred["label"][1])
    assert x[NAMES[0]+"_unknown"]==1 and x[NAMES[0]+"_caught"]==1


def test_decision_gate():
    row=dict(signals=100,scored=100,eligible=5,observed_s=3600)
    for i,k in enumerate(NAMES):
        row.update({k+"_loss":1+i,k+"_alerts":4,k+"_caught":3,k+"_false":1})
    df=pd.DataFrame([row]*20)
    assert decision(df)["passes"]
    assert not decision(df.iloc[:-1])["passes"]
    df[NAMES[1]+"_loss"]=1
    assert decision(df)["statistical"]=="inconclusive"
