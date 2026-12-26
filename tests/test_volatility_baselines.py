import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_volatility_baselines import *
def test_purge():
    a=ms('2026-02-01');b=ms('2026-03-01');z=ms('2026-04-01');s=np.array([a-700000,a-1000,a,b-1000,b,z-1000]);d=pd.DataFrame({'available_ms':s,'label_end_ms':s+600000});assert [len(x) for x in split(d,'2026-03')]==[1,1,1]
def test_metrics():
    assert metrics([1,2],[1,2])['mae']==0
    assert metrics([1,2],[1,2])['r2']==1
def test_dst():
    d=temporal(pd.DataFrame({'available_ms':[ms('2026-03-06 14:30'),ms('2026-03-09 13:30')]}));assert list(d.minutes_from_open)==[0,0]
def test_fold():
    rng=np.random.default_rng(42);s=np.arange(ms('2025-12-01'),ms('2026-04-01'),3600000);d=pd.DataFrame({'available_ms':s,'label_end_ms':s+600000});
    for k in P+E+C+I:d[k]=rng.uniform(1,10,len(d))
    d['rv_60s']=d['past_rv_60s']+rng.random(len(d));d['strict_rv_60s']=d.rv_60s;d=temporal(d)
    with threadpool_limits(limits=1):r,b,c=run_fold(d,'2026-03',60,300,True)
    assert len(r)==36 and c['train']==300 and len({x['n'] for x in r})==1
