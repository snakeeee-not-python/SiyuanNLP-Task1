import os, sys, math, time, json, re, gc, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
log = print
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file
import r199_enc as e
from r142_run import digest as sha
@torch.inference_mode()
def dense(net,seq,win,deadline=lambda: None):
    # Equal total weight per original token, including the ends of long articles.
    rows=[];left=[];weights=[];link=[0]
    width=win-2
    for j,text in enumerate(seq):
        n=len(text)
        length=max(0,n-width)
        edge=np.unique(np.rint(np.linspace(0,length,1+math.ceil(length/(.78*width)))).astype(int))
        count=np.zeros(n,'f')
        for x in edge:count[x:x+width]+=1
        assert (count>0).all() and n
        for x in edge:
            rows.append(j);left.append(x)
            weights.append(np.sum(1./count[x:x+width])/n)
        link.append(len(rows))
    vals=np.empty((len(rows),5),'f')
    for j in range(0,len(rows),12):
        deadline()
        q=rows[j:j+12]
        t=np.ones((len(q),win),'i8');t[:,0]=0
        for k,i in enumerate(q):
            a=left[j+k]
            text=seq[i][a:a+width]
            t[k,1:1+len(text)]=text;t[k,1+len(text)]=2
        ids=torch.from_numpy(t).cuda()
        s,x=net(ids)
        mask=ids.gt(2);n=mask.sum(1).clamp_min(1)
        z=x[:,:,2]-x[:,:,0]
        hi=z.masked_fill(~mask,-1000.).topk(8,1).values
        lo=(-z).masked_fill(~mask,-1000.).topk(8,1).values
        def avg(y):return y.masked_fill(y<-900.,0.).sum(1)/n.clamp_max(8)
        vals[j:j+len(q)]=torch.cat([s,avg(hi)[:,None],avg(lo)[:,None]],1).cpu().numpy()
    w=np.asarray(weights,'f')
    ix=np.asarray(link[:-1])
    assert np.allclose(np.add.reduceat(w,ix),1.,atol=3e-6) and np.isfinite(vals).all()
    raw=np.add.reduceat(w[:,None]*vals,ix,axis=0)
    score=vals[:,2]-vals[:,0]
    gap=raw[:,2]-raw[:,0]
    return dict(s=gap,logits=raw,high=np.maximum.reduceat(score,ix),low=np.minimum.reduceat(score,ix),count=np.diff(link).astype('i4'))

def getdeb():
    from predict212 import SIGNATURES
    p=e.out/'r211.safetensors'
    assert sha(p)==SIGNATURES['r211']
    net=e.Detector().float().cuda()
    ck=load_file(str(p));assert set(ck)=={k for k,v in net.named_parameters() if v.requires_grad}
    net.load_state_dict(ck,strict=False)
    return net.eval()

@torch.inference_mode()
def tiledeb(net,seq,deadline=lambda: None):
    q=[];weight=[];link=[]
    for row in seq:
        link.append(len(q));n=len(row)
        if n<=381:
            q.append([1]+row+[2]);weight.append(1.);continue
        edge=np.rint(np.linspace(0,n-381,1+math.ceil((n-381)/298))).astype(int)
        coverage=np.zeros(n,'f')
        for x in edge:coverage[x:x+381]+=1.
        assert (coverage>0).all()
        for x in edge:
            q.append([1]+row[x:x+381]+[2])
            weight.append(float((1./coverage[x:x+381]).sum()/n))
    p=np.zeros((len(q),3),'f')
    ids=np.argsort(list(map(len,q)))
    tic=time.time()
    for j in range(0,len(q),12):
        deadline()
        ix=ids[j:j+12]
        p[ix]=net(e.batch(q,ix)).cpu().numpy()
        if j%12000==0:log('deberta',j,len(q),int(time.time()-tic))
    assert np.isfinite(p).all() and np.allclose(np.add.reduceat(weight,link),1.,atol=2e-5)
    mean=np.add.reduceat(p*np.array(weight)[:,None],link,axis=0)
    s=p[:,2]-p[:,0]
    return dict(s=mean[:,2]-mean[:,0],logits=mean.astype('f'),lo=np.minimum.reduceat(s,link),hi=np.maximum.reduceat(s,link),count=np.diff(link+[len(q)]))
