import scripts.liquidity_robustness as r
from scripts.liquidity_robustness import np,pd,T


def test_strict_lags():
    t=np.arange(0,130000,1000)
    b=np.full(len(t),100.)
    a=b+np.arange(len(t))
    s=np.array([62000])
    f=r.audit(t,b,a,s)
    assert (f.prior[0],f.lag60[0])==(61,1)
    a[t>=62000]+=20
    assert r.audit(t,b,a,s)[r.X].equals(f[r.X])


def test_exclusion_priority():
    t=np.arange(0,130000,1000)
    b=np.ones(len(t))
    s=np.array([1000,62000,125000,129000])
    for mask,reason in [(t>=0,"valid"),((t<60000)|(t>62000),"stale_exit"),
                        ((t<10000)|(t>50000),"gap"),(t==0,"entry")]:
        f=r.audit(t[mask],b[mask],2*b[mask],s)
        assert f.reason[0]==reason
        if reason=="valid":
            assert f.reason.tolist()==["valid","valid","boundary","entry"]
            assert f.fallback[0]


def test_missing_bounds():
    f=pd.DataFrame(dict(Clock=[.2,.9],Spread=[.1,.1],widen1=[0,np.nan]))
    assert np.allclose(r.bounds(f),[-.385,.415])


def test_synthetic_report(tmp_path):
    days=np.arange(70)
    f=pd.DataFrame({T:days*86400000,"day":days,"month":3+days//10,"Clock":.2,
        "Spread":.4,"widen1":0.,"gap_ms":500,"age":100,"frequency":4.,
        "session":1,"hour":9,"reason":"valid"})
    f.loc[0,"widen1"]=np.nan
    r.report(f,tmp_path)
    p=pd.read_csv(tmp_path/"paired.csv")
    assert len(p)==9 and np.allclose(p.delta,-.12)
    assert p.n.tolist()[:3]==[69,69,60]

