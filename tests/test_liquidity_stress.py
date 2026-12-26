import scripts.liquidity_stress as s
from scripts.liquidity_stress import T,H,np,pd


def sample():
    start=s.d.stamp("2026-03-04")+10*H
    t=start+np.arange(500)*62500
    return pd.DataFrame({T:t,"day":t//s.DAY,"month":3,"session":0,"Clock":.1,
                         "end60":t+61000,"widen1":1.})


def test_boundaries():
    a=s.d.stamp("2026-03-04")+13*H
    t=a+np.array([-61001,-61000,0,3*H,3*H+H//4,6*H])
    lost,discard,recovery=s.outage(t,t+61000)
    assert np.flatnonzero(lost).tolist()==[2,3]
    assert np.flatnonzero(discard).tolist()==[1,2,3]
    assert np.flatnonzero(recovery).tolist()==[4]


def test_strict_delay():
    f=sample()
    cut=f[T][0]+2*H
    f.loc[99,"end60"]=cut-300000
    f.loc[100:110,"end60"]=cut-299999
    p=s.replay(f)
    assert p.delay5[116]==.1 and p.Nominal[116]>.1
    assert (p.delay1440==.1).all()


def test_hold_and_feed():
    f=sample()
    p=s.replay(f)
    lost,discard,_=s.outage(f[T].to_numpy(),f.end60.to_numpy())
    assert np.array_equal(p.Feed.isna(),lost)
    assert p.Hold[180]==p.Nominal[116] and p.Hold[350]==p.Nominal[350]
    f.loc[discard,"widen1"]=0
    q=s.replay(f)
    assert np.allclose(p.Feed,q.Feed,equal_nan=True)
    assert q.Nominal[400]!=p.Nominal[400]


def test_cross_month():
    f=sample().iloc[:120].copy()
    f[[T,"end60"]]+=28*s.DAY-12*H
    f["day"]=f[T]//s.DAY
    f.loc[f[T]>=s.d.stamp("2026-04-01"),"month"]=4
    p=s.replay(f)
    assert p.Continuous.iloc[-1]==1 and np.isnan(p.Reset.iloc[-1])


def test_pipeline(tmp_path):
    p=s.replay(sample())
    s.report(p,tmp_path)
    rows=pd.read_csv(tmp_path/"paired.csv")
    assert rows.loc[0,"n"]==384
    assert (rows.loc[rows.model=="Feed","delta"]>=-1).all()
