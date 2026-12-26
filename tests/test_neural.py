import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from src.ml.neural import *
def test_shapes():
 torch.set_num_threads(1)
 for kind in ('static','mlp','cnn','multiscale'):
  m=Model(kind);z=m(*(torch.zeros(2,24,n) for _,n in SCALES),torch.zeros(2,2));assert z.shape==(2,33);loss(z,torch.zeros(2,15),torch.zeros(2,6,dtype=torch.long),torch.zeros(15),torch.ones(15)).backward()
def test_masks():
 t=np.arange(100)*1000;s=np.zeros(100);s[90:]=1;x=np.ones((100,12),np.float32);x[99,0]=np.nan;a=windows(t,s,x,99000)[0];assert a[12].sum()==9;assert a[0,-1]==0;assert a[13].sum()==10
