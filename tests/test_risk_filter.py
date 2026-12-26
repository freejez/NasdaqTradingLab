import numpy as np
import pandas as pd
from scripts.risk_filter import T,FILTERS,path_stats,recent,match,opportunities
from scripts.summarize_risk_filter import weights,tail_loss,outcomes,contrast


def test_window_open_left():
    t=np.array([0,59000,60000,61000,121000])
    a=np.array([True,False,False,True,False])
    assert recent(t,a).tolist()==[True,True,False,True,False]
    assert np.array_equal(recent(t[:3],a[:3]),recent(t,a)[:3])


def test_executable_paths():
    t=np.arange(0,63000,100)
    bid=np.full(len(t),100.)
    ask=bid+2
    bid[40]=82
    ask[40]=85
    ask[50]=140
    bid[50]=138
    r=path_stats(t,bid,ask,np.array([1000,62000]))
    assert r.long_mae.iloc[0]==20 and r.short_mae.iloc[0]==40
    assert r.widen.iloc[0]==1 and r.gap_ms.iloc[0]==100
    assert r.L60.iloc[0]==r.S60.iloc[0]==-3
    assert np.isnan(r.long_mae.iloc[1])
    row=r.iloc[:1].assign(Momentum=1)
    assert outcomes(row).stop20.iloc[0]==1
    assert outcomes(row,True).stop40.iloc[0]==1


def test_matching_and_independent_grid():
    t=np.array([1000,62000,63000,125000,187000])
    a=np.array([False,False,True,True,True])
    x=pd.DataFrame({T:t,"Momentum":[1,-1,1,1,-1],"past_rv_60s":[10]*5,
                    "session":[0,0,0,0,1],"Technical":a,"Technical_quiet":a,
                    "ClockRV_quiet":a,"MotionClockRV_quiet":a})
    assert match(x).tolist()==[-1,-1,1000,-1,-1]
    result=opportunities(x,8)
    assert result.loc[result.baseline,T].tolist()==[1000,63000,125000,187000]


def test_daily_equal_exposure():
    x=pd.DataFrame(False,index=[3,4,9,10,12],columns=FILTERS)
    x["day"]=[0,0,0,1,1]
    x.loc[[3,4],"RV"]=True
    x.loc[[10,12],"Technical"]=True
    w,n=weights(x)
    assert n.tolist()==[1,0]
    assert np.allclose(w.sum(),1)
    assert w.loc[9,"RV"]==1 and w.loc[9,"Technical"]==1/3


def test_fractional_tail():
    assert np.isclose(tail_loss(np.array([-10.,-5.,1.]),np.array([.5,1.5,18.])),7.5)
    assert np.isclose(tail_loss(np.array([-100.,-1.]),np.array([0.,1.])),1.)

