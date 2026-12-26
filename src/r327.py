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
import r142_run as R
def lm_heads(depth):
    return nn.ModuleList([nn.ModuleList([nn.ModuleList([R.Delta(2560,4096),R.Delta(2560,1024)])
                          for i in range(depth)]) for k in range(3)]).cuda()

def shared(base,ids,depth):
    x=F.embedding(ids,base.emb)
    for k in range(36-depth):x=R.layer(base,k,x)
    return x

def finish(base,head,x):
    for i,ad in enumerate(head):x=R.layer(base,36-len(head)+i,x,ad)
    return R.norm(x,base.last)

def lm_features(base,net,ids,size):
    valid=torch.arange(1,ids.shape[1],device=ids.device)[None,:]<size[:,None]
    tok=ids[:,1:][valid]
    ix=shared(base,ids[:,:-1],len(net[0]))
    vals=[]
    for k in range(3):
        h=finish(base,net[k],ix)[valid]
        ls=[]
        for start in range(0,len(h),512):
            s=slice(start,start+512)
            logits=F.linear(h[s],base.emb).float()
            a=logits.gather(1,tok[s,None])
            log_z=logits.logsumexp(1,keepdim=True)
            r=(logits>a).sum(1).float().log1p()
            # Full softmax over the vocabulary, in natural log units.
            lp=logits.sub_(log_z)
            entropy=-(lp.exp()*lp).sum(1)
            ls.append(torch.stack([(a-log_z)[:,0],r,entropy],1))
            del lp,logits
        vals.append(torch.cat(ls))
    return torch.stack(vals,2).cpu().numpy()

def summarize(vals):
    # vals = predicted positions x [logp,logrank,entropy] x [H,G,R]
    # Do not standardize using other documents in the prediction batch.
    assert vals.ndim==3 and vals.shape[0]>0 and vals.shape[1:]==(3,3)
    lp,lr,ent=vals.transpose(1,0,2)
    out=[lp.mean(0),lr.mean(0),ent.mean(0)]
    for a,b in ((2,0),(1,0),(1,2)):
        diff=lp[:,a]-lp[:,b]
        out.extend([np.quantile(diff,[.025,.1,.25,.5,.75,.9,.975]),
                    [diff.std(),(diff>0).mean(),np.abs(diff).mean(),
                    (lr[:,a]<lr[:,b]).mean(),(lr[:,a]>lr[:,b]).mean(),
                    diff.clip(-.5,.5).mean(),(diff*(ent[:,a]+ent[:,b])*.5).mean()]])
        # Local concentration of evidence can reveal partial editing.
        windows=[w.mean() for w in np.array_split(diff,max(1,len(diff)//48))]
        out.append([min(windows),max(windows),np.std(windows)])
    return np.concatenate(out).astype('f')

def score_lm(base,net,p,order,cap=768):
    net.eval()
    width=(np.minimum(p.sz[order],cap)+127)//128
    target=None
    tic=time.monotonic();n=0
    with torch.inference_mode():
        for level in sorted(set(width),reverse=True):
            w=int(level)*128; batch=max(2,3072//w)
            subset=np.flatnonzero(width==level)
            for k in range(0,len(subset),batch):

                sel=subset[k:k+batch]
                ids,sz,_=p.batch(order[sel],w)
                summary=lm_features(base,net,ids,sz)
                lengths=sz.cpu().numpy()-1
                assert lengths.min()>=1 and lengths.sum()==len(summary)
                vec=np.stack([summarize(x) for x in np.split(summary,lengths.cumsum()[:-1])])
                if target is None:target=np.empty((len(order),vec.shape[1]),'f')
                target[sel]=vec;n+=len(sel)
                if n%1000<batch or n==len(order):log('LM read',n,len(order),'seconds',round(time.monotonic()-tic,1))
    return target
