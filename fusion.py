"""Offline R461-A final-stage replay. Does not load the reference labels."""
from pathlib import Path
import numpy as np, json, hashlib, sys
root=Path(__file__).resolve().parent
cfg=json.loads((root/'config.json').read_text())
def decode(x,key):
 p=cfg[key];x=x.astype(float)
 if p['kind']=='lm':
  r=x[:,:9].reshape(len(x),3,3)
  x=np.column_stack([(r[:,:,1:]-r[:,:,:1]).reshape(len(x),-1),x[:,9:]])
 return ((x-p['mean'])/p['scale']).clip(-6,6)@np.array(p['beta']).T+p['bias']
def hr(x):return x[:,2]-x[:,0]
def predict(d):
 base,g=d['out'].T;base=base.astype(int)
 gate=d['gate'];hp=cfg['hp']
 q=d['r435'].astype(float)@np.array(cfg['cal']['w'])+cfg['cal']['b']
 z=np.zeros_like(q)
 mask=(base!=0)&(abs(gate.min(1))<=1.25001)
 z[mask]=decode(d['r346'],'reader')
 margin=g+hp['a']*np.clip(hr(q)-hr(d['old']),-5,5)+hp['t']
 need=(base!=1)&(abs(margin)<=2.37501)
 margin[need]+=hp['b']*hr(decode(d['r327'],'lm')).clip(-5,5)
 odds=z[:,1,None]-z[:,[0,2]]
 gr=np.where((base!=0)&(z.argmax(1)!=0),np.where((gate+hp['gen']*odds.clip(-5,5)).min(1)>0,1,2),base)
 h=np.where(base==1,1,np.where(margin>0,2,0))
 return np.where(h==base,gr,np.where((gr==base)|(h==gr),h,base))
