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
from r142_run import Base, Tune, digest
class Blocks:
    def __init__(self,base):
        self.parts=base.blocks[:24]
    def __getitem__(self,k):
        return Base.fuse(self.parts[k])

def reader(directory,heads,stream=False):
    base=Base(Path(directory),stream=stream)
    base.blocks=Blocks(base) if stream else base.blocks[:24]
    if stream:base.emb=base.emb.cuda()
    nets=[]
    for path,h in heads:
        assert digest(path)==h
        net=Tune(145,2560)
        net.load_state_dict(load_file(str(path),device='cpu'))
        nets.append(net.eval().cuda())
    assert len(nets)<=2
    return base,nets

def reader8(directory,head,expected,stream):
    """Use the two original 8B shards needed for the first 15 layers. Never fetch weights automatically."""
    from contextlib import ExitStack
    from types import SimpleNamespace
    from safetensors import safe_open
    from r141 import WEIGHTS
    assert digest(head)==expected
    path=Path(directory)
    files={k:path/k for k in WEIGHTS}
    if not files['index.json'].exists():files['index.json']=path/'model.safetensors.index.json'
    for key,file in files.items():assert digest(file)==WEIGHTS[key],key
    index=json.loads(files['index.json'].read_text())['weight_map']
    with ExitStack() as stack:
        src={k:stack.enter_context(safe_open(str(p),framework='pt',device='cpu')) for k,p in files.items() if k.endswith('.safetensors')}
        def get(k):return src[index[k]].get_tensor(k)
        base=SimpleNamespace(stream=stream,blocks=[],emb=get('model.embed_tokens.weight').cuda())
        for i in range(15):
            def w(k):return get(f'model.layers.{i}.{k}.weight')
            parts=[w('input_layernorm'),*[w('self_attn.'+k) for k in ('q_proj','k_proj','v_proj','q_norm','k_norm','o_proj')],
                   w('post_attention_layernorm'),w('mlp.gate_proj'),w('mlp.up_proj'),w('mlp.down_proj')]
            base.blocks.append(parts if stream else Base.fuse(parts))
    if stream:base.blocks=Blocks(base)
    phase=torch.outer(torch.arange(1536).float(),1/(1.e6**(torch.arange(0,128,2).float()/128))).repeat(1,2)
    base.rope=[v[None,None].bfloat16().cuda() for v in (phase.cos(),phase.sin())]
    net=Tune(146,base.emb.shape[1])
    net.load_state_dict(load_file(str(head),device='cpu'))
    return base,[net.eval().cuda()]
