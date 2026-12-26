import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pandas as pd
from research.regime_opportunity import enrich,metrics,analyze

def test_causal():
    a=enrich(pd.DataFrame({'signal_ms':[999,1000,1999,5001]}),pd.DataFrame({'available_ms':[1000,2000],'x':[1,2]}))
    assert pd.isna(a.x.iloc[0]) and a.x.iloc[1]==1 and a.x.iloc[2]==1 and pd.isna(a.x.iloc[3])
def test_metrics():
    assert metrics([2,-1])['profit_factor']==2

def test_buckets():
    a=pd.DataFrame({'candidate':['C01']*10,'date':['2026-01-01']*10,'pnl':range(10),'x':range(10)})
    c,q,p,m=analyze(a,['x']); assert p.n.sum()==10 and c.valid.iloc[0]==10
