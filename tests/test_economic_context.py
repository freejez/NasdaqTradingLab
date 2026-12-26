import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_economic_context import *
def test_strict():
    c=context(np.array([1000]),{2000:{'importance':3,'count':1,'codes':'x'}},[],False)
    assert np.isnan(c['seconds_to_next_event'][0])
def test_proxy():
    c=context(np.array([1000,2000,3000]),{2000:{'importance':3,'count':1,'codes':'x'}},[],True)
    assert np.allclose(c['seconds_to_next_event'][:2],[1,0]) and np.isnan(c['seconds_to_next_event'][2])
def test_labels():
    t=np.arange(0,2000000,100);b=100+t/1000;a=b+2
    x=labels(t,b,a,np.array([700000]),np.array([1]),np.array([701000]))
    assert x['market_return_5s'][0]==5 and x['net_return_5s'][0]==2 and x['shock_5s'][0]==1
    assert np.isclose(x['rv_5s'][0],np.sqrt(5))
def test_gap():
    t=np.arange(0,2000000,100);t=t[(t<701000)|(t>740000)];b=100+t/1000
    x=labels(t,b,b+2,np.array([700000]),np.array([1]),None)
    assert np.isnan(x['rv_60s'][0]) and np.isnan(x['shock_5s'][0])
def test_history():
    ev={100000*i:{'importance':3,'count':1,'codes':'x'} for i in range(1,8)}
    w=[{'cluster_ms':str(t),'horizon_s':'60','codes':'x','post_rv':'2','post_spread_max':'3'} for t in ev]
    c=context(np.array([560000,560001,600000]),ev,w,True)
    assert c['hist_n'].tolist()==[4,5,5] and np.isnan(c['hist_post_rv_q50'][0])
