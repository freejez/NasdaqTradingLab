import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_economic_impact import *
def test_cluster():
 r=dict(time_mode='0',scheduled_ms='1000',importance='2',code='cpi');assert clusters([r,r])[1000]['count']==2
 def_unused=0
def test_window():
 t=np.arange(0,60000,100);b=np.arange(len(t),dtype=float)+100;r=window(t,b,b+2,0,60000);assert r['spread_max']==2 and r['ticks']==600
 assert window(t,b,b+2,100000,160000) is None
def test_distance():
 assert list(distance(np.array([0,5,20]),np.array([3,10])))==[3,2,10]
