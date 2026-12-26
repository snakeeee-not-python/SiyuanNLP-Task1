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
LORA_FROM = 28

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def rms(x):
    z=x.float()
    return z*torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-6)

def norm(x,w):
    return w*rms(x).to(x.dtype)

def rotate(x,cos,sin):
    l,r=x.chunk(2,dim=-1)
    return x*cos+torch.cat([-r,l],dim=-1)*sin

class Base:
    """Use all 36 Qwen3 blocks. Pool final pre-output-norm activations as in R13.
    No unembedding, sampled tokens, cross-document attention or left padding.
    """
    def __init__(self,path,stream=False):
        cfg=json.loads((path/'config.json').read_text())
        assert [cfg[k] for k in ('hidden_size','num_hidden_layers','head_dim','num_attention_heads',
            'num_key_value_heads','rope_theta','rms_norm_eps','intermediate_size')]==[2560,36,128,32,8,1e6,1e-6,9728]
        self.stream=stream
        index=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        from contextlib import ExitStack
        with ExitStack() as stack:
            src={k:stack.enter_context(safe_open(str(path/k),framework='pt',device='cpu'))
                 for k in set(index.values())}
            def get(k):
                t=src[index[k]].get_tensor(k)
                if t.dtype!=torch.bfloat16:raise ValueError(k)
                return t
            self.emb=get('model.embed_tokens.weight')
            if not stream:self.emb=self.emb.cuda()
            self.blocks=[]
            for i in range(36):
                def w(key):return get(f'model.layers.{i}.{key}.weight')
                a='self_attn.'
                weights=[w('input_layernorm'),w(a+'q_proj'),w(a+'k_proj'),w(a+'v_proj'),
                         w(a+'q_norm'),w(a+'k_norm'),w(a+'o_proj'),w('post_attention_layernorm'),
                         w('mlp.gate_proj'),w('mlp.up_proj'),w('mlp.down_proj')]
                self.blocks.append(weights if stream and i<LORA_FROM else self.fuse(weights))
        theta=1/(1.e6**(torch.arange(0,128,2).float()/128))
        phase=torch.outer(torch.arange(1536).float(),theta).repeat(1,2)
        self.rope=[v[None,None].bfloat16().cuda() for v in (phase.cos(),phase.sin())]

    @staticmethod
    def fuse(weights):
        pre,q,k,v,nq,nk,op,post,gate,up,down=weights
        return (pre.cuda(),torch.cat((q,k,v)).cuda(),nq.cuda(),nk.cuda(),op.cuda(),
                post.cuda(),torch.cat((gate,up)).cuda(),down.cuda())

    def encode(self,ids,size,adapters=None,*,stop=36):
        # A cached tensor is the BF16 residual stream just after block 28.
        b,t=ids.shape[:2]
        begin=LORA_FROM if ids.ndim==3 else 0
        assert stop in (LORA_FROM,36) and begin<stop
        x=ids if begin else F.embedding(ids.cpu() if self.stream else ids,self.emb).cuda()
        cs=[v[:,:,:t] for v in self.rope]
        def split(v):return v.view(b,t,-1,128).transpose(1,2)
        for i in range(begin,stop):
            block=self.blocks[i]
            pre,qkv,nq,nk,op,post,up,down=self.fuse(block) if self.stream and i<LORA_FROM else block
            h=norm(x,pre)
            q,k,v=F.linear(h,qkv).split((4096,1024,1024),dim=-1)
            if adapters is not None and i>=LORA_FROM:
                q=q+adapters.q[i-LORA_FROM](h)
                v=v+adapters.v[i-LORA_FROM](h)
            q=rotate(norm(split(q),nq),*cs)
            k=rotate(norm(split(k),nk),*cs)
            att=F.scaled_dot_product_attention(q,k.repeat_interleave(4,1),
                                                split(v).repeat_interleave(4,1),is_causal=True)
            x=x+F.linear(att.transpose(1,2).reshape(b,t,4096),op)
            g,u=F.linear(norm(x,post),up).chunk(2,dim=-1)
            x=x+F.linear(F.silu(g)*u,down)
        if stop==LORA_FROM:return x
        pos=torch.arange(t,device=x.device)[None,:]
        ok=(pos<size[:,None]) & (pos>=(size//4).clamp_max(8)[:,None])
        weight=ok.float()/ok.sum(1,keepdim=True).clamp_min(1)
        return (rms(x)*weight[:,:,None]).sum(1)
def layer(base,i,x,adapt=None):
    b,t,d=x.shape
    cs=[v[:,:,:t] for v in base.rope]
    def split(v):return v.view(b,t,-1,128).transpose(1,2)
    pre,qkv,nq,nk,op,post,up,down=base.blocks[i]
    h=norm(x,pre)
    q,k,v=F.linear(h,qkv).split((4096,1024,1024),dim=-1)
    if adapt is not None:
        q=q+adapt[0](h);v=v+adapt[1](h)
    q=rotate(norm(split(q),nq),*cs)
    k=rotate(norm(split(k),nk),*cs)
    att=F.scaled_dot_product_attention(q,k.repeat_interleave(4,1),split(v).repeat_interleave(4,1),is_causal=True)
    x=x+F.linear(att.transpose(1,2).reshape(b,t,4096),op)
    g,u=F.linear(norm(x,post),up).chunk(2,dim=-1)
    return x+F.linear(F.silu(g)*u,down)
def masked(values,ok):
    z=ok.float()
    return (values*z.unsqueeze(-1)).sum(1)/z.sum(1,keepdim=True).clamp_min(1.)

class Delta(nn.Module):
    def __init__(self,d,out):
        super().__init__()
        self.a=nn.Linear(d,12,bias=False)
        self.b=nn.Linear(12,out,bias=False)
        nn.init.zeros_(self.b.weight)
    def forward(self,x):
        return 2*F.linear(F.linear(x,self.a.weight.to(x.dtype)),self.b.weight.to(x.dtype))

TASK={145:(19,6,768,2),146:(15,5,768,2),147:(24,4,640,2),148:(22,6,768,2),
      149:(36,6,640,2),150:(18,5,768,2),151:(15,5,1152,1),152:(28,5,768,2)}

class Tune(nn.Module):
    def __init__(self,num,d):
        super().__init__()
        self.num=num
        self.depth,self.depth2,_,_=TASK[num]
        self.adapter=nn.ModuleList([nn.ModuleList([Delta(d,4096),Delta(d,1024)]) for _ in range(self.depth2)])
        self.drop=nn.Dropout(.10)
        self.head=nn.Linear(d,3)
        self.lex=nn.Sequential(nn.Linear(d,96),nn.SiLU(),nn.Linear(96,3))
        if num in (147,152):
            self.pre=nn.Linear(d,96)
            self.next=nn.Linear(d,96)
            self.match=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,3))
        if num in (150,151):
            self.neighbor=nn.Sequential(nn.Linear(d,144),nn.SiLU())
            self.local=nn.Sequential(nn.Conv1d(144,96,5,padding=2),nn.SiLU(),nn.Conv1d(96,3,1))
    def forward(self,base,ids,size):
        x=F.embedding(ids,base.emb)
        start=self.depth-self.depth2
        for k in range(self.depth):x=layer(base,k,x,None if k<start else self.adapter[k-start])
        x=rms(x)
        pos=torch.arange(ids.shape[1],device='cuda')[None,:]
        ok=(pos<size[:,None])&(pos>=(size[:,None]//4).clamp_max(8))
        if self.num in (147,152):
            # Interaction of preceding context with the chosen word (R147)
            # or with the word-conditioned change in representation (R152).
            context=self.pre(x[:,:-1])
            token=rms(F.embedding(ids[:,1:],base.emb)) if self.num==147 else x[:,1:]-x[:,:-1]
            local=self.match(context*self.next(token))
            local=F.pad(local,(0,0,1,0))
        elif self.num in (150,151):
            residual=self.neighbor(x)*ok.unsqueeze(2)
            if self.num==150:residual=residual-masked(residual,ok)[:,None]
            local=self.local((residual*ok.unsqueeze(2)).transpose(1,2)).transpose(1,2)
        else:local=self.lex(x)
        doc=masked(x,ok)
        if self.num==151:
            weights=(local[:,:,2]-local[:,:,0]).abs().masked_fill(~ok,-1e4).softmax(1)
            doc=.66*doc+.34*(weights[:,:,None]*x).sum(1)
        pred=self.head(self.drop(doc))
        if self.num in (145,147,148,150,152):
            pred=pred+.4*masked(local,ok)
        return pred,local,ok,doc
