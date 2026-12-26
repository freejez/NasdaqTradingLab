from scripts.shock_robustness import spaced,draws,matched,np,pd

def test_spacing():
    t=np.array([1000,59999,61000,62000])
    a=np.ones(len(t),bool)
    assert spaced(t,a,60).tolist()==[True,False,True,False]
    assert np.array_equal(spaced(t[:2],a[:2],60),spaced(t,a,60)[:2])

def test_blocks():
    m=np.repeat([3,5,7],8)
    i=draws(m,3,100)
    assert (m[i]==m).all()
    assert np.array_equal(i,draws(m,3,100))
    assert ((i[:,1]-i[:,0])%8==1).all()

def test_budget():
    x=pd.DataFrame(dict(month=[3,3],subset=["early"]*2,gap=[60]*2,
                        episodes=[10,20],caught=[5,14],false=[6,9]))
    y=matched(x)
    assert y.expected_caught.tolist()==[5,7]
    assert y.expected_false.tolist()==[6,4.5]
