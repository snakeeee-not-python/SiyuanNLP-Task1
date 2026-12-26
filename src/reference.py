import os, sys, math, time, json, re, gc, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
log = print
def legacy(texts,extra=None):
    """Keep the published R314 runner intact. Reuse its components and apply
    the bounded increment right before its final H/R decision."""
    
    import predict269 as k
    import r199 as a
    from predict212 import small_readers,cues,marks,shortlist,style_amount,voice,narrative
    from prepare import lang
    import torch
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.77 if torch.cuda.mem_get_info()[1]<18*2**30 else .9)
    paths={i:(a.root if i in ('r145','r146') else a.out)/(i+'.safetensors') for i in ['r145','r146','r207','r208','r220']}
    with torch.inference_mode():
        z,new=k.block_read(texts,ROOT/'models/r13/q3b8',paths,'R314')
    z.update(small_readers(texts,['r211','r214']))
    z['r221']=k.tiled(texts)
    topics=a.topical_model('cpu')(texts)
    flag=marks(texts)
    info,vv,ll=cues(texts),style_amount(voice(texts)),np.asarray([lang(t) for t in texts])
    _,s=dict(shortlist(z,info,topics,vv,flag,ll))['R227']
    gate=k.generation_gate(z,info,topics,vv,ll,new['gate'])
    v=(gate.min(1)>0).astype(int)
    s=s+k.review_prose(texts,z,topics,ll,info,a.root)
    foreign=~np.isin(ll,['ar','zh','de','en','pt','fr'])|info[:,0]
    plain=1.-np.maximum(narrative(topics),vv)
    h=z['r145'][:,2]-z['r145'][:,0]
    s=s+.15*foreign*plain*(new['r302']-h)
    s=s+.15*foreign*(1.-plain)*(new['r255']-h)
    def decide(x):return k.compare(v,x,flag,z,new['r145'],new['r146'])
    if extra is None:
        a=new['r145']-(z['r145'][:,2]-z['r145'][:,0])
        b=new['r146']-(z['r146'][:,2]-z['r146'][:,0])
        mod=.15*np.where((a>0)&(b>0),np.minimum(a,b),np.where((a<0)&(b<0),np.maximum(a,b),0.))
        gap=np.where(v==1,-1e6,np.where(flag,1e6,s+mod))
        label=decide(s)
        assert np.array_equal(gap>0,label==2)
        return np.column_stack([label,gap]),z['r145'],gate
    return decide(s),decide(s+extra)
