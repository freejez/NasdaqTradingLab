import numpy as np
import pandas as pd
from scripts.directional_edge import quotes,split,gate,d,H
from scripts.summarize_directional_edge import bootstrap,outcomes


def test_latency_sides_and_cost():
    t=np.arange(0,63000,100)
    bid=t/1000+100
    s=np.array([1000,62000])
    q=quotes(t,bid,bid+2,s,500,H,True)
    assert q.entry.iloc[0]==1500
    for h in H:
        assert np.isclose(q[f"L{h}"].iloc[0],h-3)
        assert np.isclose(q[f"S{h}"].iloc[0],-h-3)
        assert np.isnan(q[f"L{h}"].iloc[1])
        assert q[f"down{h}"].iloc[0]==0
    assert np.allclose(outcomes(q,5,np.array([1,0])),[2,0])


def test_reject_gap_and_invalid():
    t=np.arange(100)*1000
    b=np.ones(100)
    b[5]=-1
    assert np.isnan(quotes(t,b,b+1,np.array([1000]),200,H).L5.iloc[0])
    mask=(t<10000)|(t>50000)
    assert np.isnan(quotes(t[mask],abs(b[mask]),abs(b[mask])+1,np.array([1000]),200,H).L60.iloc[0])


def test_partition_uses_actual_end():
    a=d.stamp("2026-02-01")
    b=d.stamp("2026-03-01")
    t=np.array([a-61000,a-60500,a,b-61000,b-60500,a])
    end=t+60500
    end[-1]=-1
    tr,ca=split(t,end,3)
    assert tr.tolist()==[True,False,False,False,False,False]
    assert ca.tolist()==[False,False,True,True,False,False]


def test_gate_positive_and_negative():
    x=np.arange(1000)
    pred=np.column_stack([x,-x])
    days=x%20
    assert gate(pred,np.ones_like(pred),days)["enabled"]
    assert not gate(pred,-np.ones_like(pred),days)["enabled"]
    assert not gate(-np.ones_like(pred),pred,days)["enabled"]


def test_pairing_cash_and_empty_days():
    frame=pd.DataFrame({"first":[1.,3.,5.],"cash":[0.]*3,"second":[2.,6.,10.]})
    days=pd.Series([1,4,5])
    reps,lo,hi,_=bootstrap(frame,days,np.arange(1,6))
    assert np.allclose(reps[:,2],2*reps[:,0])
    assert lo[1]==hi[1]==0

