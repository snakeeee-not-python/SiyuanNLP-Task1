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
def trajectory(net,hidden,local,valid,logits):
    h=net.head(hidden).float()
    local=local.float()
    w=valid.float()
    n=w.sum(1).clamp_min(1.)
    def contrast(u):
        return torch.stack((u[:,:,2]-u[:,:,0],u[:,:,1]-.5*(u[:,:,0]+u[:,:,2])),dim=2)
    channels=[contrast(h)]
    if net.num==145:channels.append(contrast(local))
    x=torch.cat(channels,dim=2)
    count=n[:,None];weight=w[:,:,None]
    mean=(x*weight).sum(1)/count
    z=(x-mean[:,None])*weight
    row=[logits.float()-logits.float().mean(1,keepdim=True),count.log(),mean]
    std=(z.square().sum(1)/count).clamp_min(.0001).sqrt()
    row+=[std,(z.abs().sum(1)/count)/std]
    scaled=(z/std[:,None]).clamp(-5,5)
    row+=[scaled.pow(3).sum(1)/count,scaled.pow(4).sum(1)/count]
    frac=(w.cumsum(1)-.5)/count
    # Keep the slope and the dispersion of contiguous blocks separate.
    row.append((z*frac[:,:,None]).sum(1)/count)
    for bins in [4,16]:
        gid=(frac*bins).long().clamp(0,bins-1)
        t=F.one_hot(gid,bins).float().transpose(1,2)*w[:,None,:]
        d=t.sum(2,keepdim=True)
        block=(t@z)/d.clamp_min(1.)
        row.extend([block.amax(1),block.amin(1),(block.square().sum(1)/(d>0).sum(1).clamp_min(1)).sqrt()])
    for a in (1,8,32):
        row.append((scaled[:,a:]*scaled[:,:-a]).sum(1)/((count-a).clamp_min(1.)))
    row.extend([(scaled[:,:,0]*scaled[:,:,1]).sum(1,keepdim=True)/count])
    if net.num==145:
        row.append((scaled[:,:,:2]*scaled[:,:,2:]).sum(1)/count)
    return torch.cat(row,1)
