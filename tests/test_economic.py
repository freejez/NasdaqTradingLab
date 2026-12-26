import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_economic import utc_ms,study,number
from zoneinfo import ZoneInfo
import numpy as np

def test_utc(): assert utc_ms('1970.01.01 00:00:00',ZoneInfo('UTC'))==0

def test_missing(): assert number('') is None

def test_study():
 t=np.arange(0,20001,100); b=100+t/1000; r=study(t,b,b+2,10000); x=next(x for x in r if x['phase']=='post' and x['horizon_s']==5);assert abs(x['move']-4.9)<1e-8;assert x['spread_mean']==2
