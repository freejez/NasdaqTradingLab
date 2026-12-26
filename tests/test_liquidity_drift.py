import scripts.liquidity_drift as r
from scripts.liquidity_drift import np,pd,T,H
import pytest


def sample():
    start=r.d.stamp("2026-03-01")
    t=start+np.arange(180)*62500
    return pd.DataFrame({T:t,"end60":t+61000,"month":3,"widen1":1.,
                         "Clock":.1,"Spread":.2,"age":100,"prior":2.,"frequency":4.,"rv":5.,
                         "day":t//86400000,"session":0,"zone":"normal"})


def test_cutoff_and_warmup():
    f=sample()
    cut=f[T][0]+2*H
    f.loc[114,"end60"]=cut
    p,h=r.replay(f)
    assert h.n[2]==114 and (h.last_end<h.cut_ms).all()
    assert (p.loc[p[T]<cut,"RollingClock"]==.1).all()
    assert (p.loc[p[T]>=cut,"RollingClock"]>.1).all()


def test_future_and_invalid():
    f=sample()
    f.loc[0,["widen1","end60"]]=[np.nan,-1]
    p,h=r.replay(f)
    f.loc[115:,"widen1"]=0
    q,_=r.replay(f)
    assert h.n[2]==114
    assert np.array_equal(p.RollingSpread[:173],q.RollingSpread[:173])


def test_month_reset_and_expiry():
    f=sample()
    g=f.iloc[:1].copy()
    g[[T,"end60"]]+=121*H+3*H
    a=g.copy()
    a[[T,"end60"]]+=31*24*H-124*H
    a["month"]=4
    p,h=r.replay(pd.concat([f,g,a],ignore_index=True))
    assert h.n.tail(2).tolist()==[0,0]
    assert p.RollingClock.tail(2).tolist()==[.1,.1]


def test_invalid_order():
    with pytest.raises(ValueError):
        r.replay(sample().iloc[::-1])


def test_pipeline(tmp_path):
    p,h=r.replay(sample())
    r.report(p,tmp_path)
    rows=pd.read_csv(tmp_path/"paired.csv")
    assert len(rows)==6 and rows.delta[0]<0

