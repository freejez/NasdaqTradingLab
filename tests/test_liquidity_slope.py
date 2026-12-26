import scripts.liquidity_slope as r
from scripts.liquidity_slope import np,pd,T,H
import pytest


def sample():
    t=r.d.stamp("2026-03-04")+10*H+np.arange(500)*62500
    f=pd.DataFrame({T:t,"day":t//(24*H),"month":3,"session":0,"Clock":.82,
                    "end60":t+61000,"widen1":1.,"Nominal":.82,"first24":True,"cold":False})
    lost,_,_=r.outage(t,t+61000)
    f["Feed"]=np.where(lost,np.nan,.82)
    return f


def test_monotonic_and_cold():
    x=np.linspace(-4,4,500)
    y=(x<0).astype(float)
    assert r.fit(x[:99],y[:99])==(0.,1.)
    b,a=r.fit(x,y)
    assert a>=0 and np.isfinite(b)


def test_cutoff():
    f=sample()
    cut=f[T][0]+2*H
    f.loc[114,"end60"]=cut
    p,h=r.replay(f)
    assert h.n[2]==114 and (h.last_end<h.cut).all()
    assert (p.loc[f[T]<cut,"Slope"]==.82).all()
    f.loc[114:,"widen1"]=0
    q,_=r.replay(f)
    assert np.array_equal(p.Slope[:173],q.Slope[:173])


def test_feed():
    f=sample()
    p,_=r.replay(f)
    lost,discard,_=r.outage(f[T].to_numpy(),f.end60.to_numpy())
    f.loc[discard,"widen1"]=0
    q,_=r.replay(f)
    assert np.array_equal(lost,p.SlopeFeed.isna())
    assert np.allclose(p.SlopeFeed,q.SlopeFeed,equal_nan=True)
    assert p.Slope.iloc[-1]!=q.Slope.iloc[-1]


def test_order():
    with pytest.raises(ValueError):
        r.replay(sample().iloc[::-1])


def test_pipeline(tmp_path):
    p,_=r.replay(sample())
    r.report(p,tmp_path)
    pairs=pd.read_csv(tmp_path/"paired.csv")
    assert pairs.iloc[0].n==500 and pairs.iloc[0].delta<0
    assert pairs.iloc[0].draws==10000
