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
Q=ROOT/'runs/r105/day321/q346'
DEPTH=20

CAP=640

def remat435(mlp):
    """Recompute just the early pointwise MLPs. No dropout on that path."""
    import torch
    from torch.utils.checkpoint import checkpoint
    forward=mlp.forward
    def active(x):
        if mlp.training and torch.is_grad_enabled() and x.requires_grad:
            return checkpoint(forward,x,use_reentrant=False,preserve_rng_state=False)
        return forward(x)
    mlp.forward=active

def network(tag):
    from safetensors import safe_open
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    # The training worker uses flash-linear-attention. The same model
    # provides a native PyTorch inference kernel on Windows.
    
    cfg=json.loads((Q/'config.json').read_text())['text_config']
    assert cfg['num_hidden_layers']>=DEPTH and cfg['hidden_size']==2560
    cfg.update(num_hidden_layers=DEPTH,layer_types=cfg['layer_types'][:DEPTH],use_cache=False)
    config=Qwen3_5TextConfig.from_dict(cfg)
    config._attn_implementation='sdpa'
    torch.set_default_dtype(torch.bfloat16)
    try:
        if os.environ.get('R346_SKIP_RANDOM')=='1':
            from transformers.initialization import no_init_weights
            with no_init_weights():base=Qwen3_5TextModel(config)
        else:base=Qwen3_5TextModel(config)
    finally:torch.set_default_dtype(torch.float32)
    index=json.loads((Q/'model.safetensors.index.json').read_text())['weight_map']
    from contextlib import ExitStack
    with ExitStack() as stack:
        files={s:stack.enter_context(safe_open(str(Q/s),framework='pt',device='cpu')) for s in set(index.values())}
        raw={}
        for k in base.state_dict():
            key='model.language_model.'+k
            raw[k]=files[index[key]].get_tensor(key)
        base.load_state_dict(raw,strict=True)
    del raw
    # The final norm was trained on the last layer, not this intermediate layer.
    base.norm=nn.Identity()
    base=base.cuda().requires_grad_(False)
    class Adapter(nn.Module):
        def __init__(self,orig,drop):
            super().__init__()
            self.core=orig
            self.low=nn.Linear(orig.in_features,16,bias=False)
            self.high=nn.Linear(16,orig.out_features,bias=False)
            nn.init.zeros_(self.high.weight)
            self.drop=nn.Dropout(drop)
        def forward(self,x):
            return self.core(x)+2*F.linear(F.linear(self.drop(x),self.low.weight.to(x.dtype)),self.high.weight.to(x.dtype))
    def adapt(layer,drop):
        for mod in list(layer.modules()):
            for k,v in list(mod.named_children()):
                if k in ('q_proj','v_proj','o_proj','in_proj_qkv','in_proj_z','out_proj','down_proj') and isinstance(v,nn.Linear):
                    setattr(mod,k,Adapter(v,drop))
    for layer in base.layers[-12:]:adapt(layer,.05)
    class Detector(nn.Module):
        def __init__(self):
            super().__init__()
            self.net=base
            self.read=nn.Sequential(nn.LayerNorm(2560),nn.Dropout(.1),nn.Linear(2560,3))
        def forward(self,x,size):
            # Causal attention with right padding, pooled over real tokens only.
            h=self.net(input_ids=x,use_cache=False,return_dict=True).last_hidden_state.float()
            h=h*torch.rsqrt(h.square().mean(-1,keepdim=True)+1e-6)
            mask=torch.arange(x.shape[1],device=x.device)[None,:]<size[:,None]
            avg=(h*mask[:,:,None]).sum(1)/size[:,None]
            v=self.read(avg)
            return v
    net=Detector()
    if tag=='r435':
        # Keep R425's initialized and loaded late layers and CUDA dropout stream.
        # Add zero-residual rank-16 updates to the eight previously frozen blocks.
        assert len(base.layers)==20
        with torch.random.fork_rng(devices=[]):
            for layer in base.layers[:8]:
                adapt(layer,0.)
                remat435(layer.mlp)
    net=net.cuda()
    log('Q35',DEPTH,'blocks, trainable',sum(x.numel() for x in net.parameters() if x.requires_grad))
    return net

def batch(data,ids,width):
    n,t,p=data
    pos=np.arange(width)[None]
    seq=t[p[ids,None]+np.minimum(pos,n[ids,None]-1)]
    return torch.as_tensor(seq,device='cuda',dtype=torch.long),torch.as_tensor(n[ids],device='cuda')

def score(net,data,ids):
    net.eval()
    n=data[0][ids];z=np.empty((len(ids),3),'f')
    widths=(n+127)//128;tic=time.monotonic();total=0
    with torch.inference_mode():
        for level in sorted(set(widths),reverse=True):
            width=int(level*128)
            select=np.flatnonzero(widths==level)
            bs=max(2,3072//width)
            for i in range(0,len(select),bs):
                sub=select[i:i+bs]
                z[sub]=net(*batch(data,ids[sub],width)).cpu().numpy()
                total+=len(sub)
                if total%2400<bs:log('Q35 read',total,len(ids),round(time.monotonic()-tic))
    return z
