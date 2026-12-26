import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.ml.research_v2 import routes,bins,boundary,choose_threshold

def test_routes():
 d=pd.DataFrame(dict(side=[1,-1],reversal_count=[1,0],continuation_count=[1,1]));r=routes(d);assert r['buy_reversal'].tolist()==[True,False];assert r['buy_continuation'].tolist()==[True,False]
def test_boundary():
 d=pd.DataFrame(dict(available_ms=[0,500000],entry_ms=[1,500001],exit_ms=[2,500002]));assert boundary(d,0,1000000).tolist()==[True,False]
def test_bins():
 d=pd.DataFrame(dict(target_pnl=[1,-1],target_profitable=[1,0]));assert bins(d,[.5,.6]).n.sum()==2
def test_no_trade():
 d=pd.DataFrame(dict(target_pnl=[-1]*60));assert choose_threshold(d,[.9]*60,False,lambda d,s,t:d)==float('inf')
