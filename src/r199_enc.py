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
import sentencepiece as spm
from transformers import DebertaV2Config, DebertaV2Model
from r199 import base, out
pt=SimpleNamespace(folder=base/'models/r13/mdeberta')
def batch(buf,ids):
    n=max(len(buf[k]) for k in ids)
    t=np.zeros((len(ids),(n+7)//8*8),'i8')
    for j,i in enumerate(ids):t[j,:len(buf[i])]=buf[i]
    return torch.from_numpy(t).cuda()

class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        cfg=DebertaV2Config.from_json_file(str(pt.folder/'config.json'))
        with torch.device('meta'):self.net=DebertaV2Model(cfg)
        w=load_file(str(pt.folder/'weights.safetensors'))
        d={k[len('deberta.'):]:v for k,v in w.items() if k.startswith('deberta.')}
        bad,extra=self.net.load_state_dict(d,strict=False,assign=True)
        assert not bad
        self.net.embeddings.position_ids=torch.arange(512).expand((1,-1))
        self.net.embeddings.requires_grad_(False)
        self.net.encoder.layer[:4].requires_grad_(False)
        self.pick=nn.Linear(768,1)
        self.head=nn.Sequential(nn.LayerNorm(1536),nn.Dropout(.15),nn.Linear(1536,3))
    def forward(self,t):
        mask=t.ne(0)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            f=self.net(input_ids=t,attention_mask=mask.long(),return_dict=True).last_hidden_state
            keep=t.gt(2)
            weights=self.pick(f).squeeze(-1).float().masked_fill(~keep,-1.e4).softmax(1)
            mean=keep.float()/keep.sum(1,keepdim=True).clamp_min(1)
            h=torch.cat([(f*mean.unsqueeze(2)).sum(1),(f*weights.unsqueeze(2)).sum(1)],1)
            return self.head(h).float()

class Window(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=='r214':
            from r13_xlm import Editor
            r=Editor()
            self.embed=r.embed;self.layers=r.layers
            self.layers[:3].requires_grad_(False)
        else:
            assert kind=='r215'
            self.body=Detector().net
        self.local=nn.Sequential(nn.Linear(768,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,3))
        self.doc=nn.Sequential(nn.LayerNorm(1536),nn.Dropout(.15),nn.Linear(1536,3))
    def forward(self,t):
        valid=t.ne(1 if self.kind=='r214' else 0)
        ok=t.gt(2)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if self.kind=='r214':
                h=self.embed(t)
                b,n=t.shape
                for mod in self.layers:
                    att=mod.attention.self
                    def split(proj):return proj(h).view(b,n,12,64).transpose(1,2)
                    y=F.scaled_dot_product_attention(split(att.query),split(att.key),split(att.value),attn_mask=valid[:,None,None,:],dropout_p=.05 if self.training else 0.)
                    y=mod.attention.output(y.transpose(1,2).reshape(b,n,768),h)
                    h=mod.output(mod.intermediate(y),y)
            else:h=self.body(input_ids=t,attention_mask=valid.long(),return_dict=True).last_hidden_state
            aux=self.local(h).float()
            importance=(aux[:,:,0]-aux[:,:,2]).abs().detach().clamp(max=4.).masked_fill(~ok,-1.e4)
            local=(h*importance.softmax(-1).unsqueeze(-1)).sum(1)
            mean=(h*ok.unsqueeze(-1)).sum(1)/ok.sum(1).clamp_min(1).unsqueeze(-1)
            return self.doc(torch.cat([mean,local],dim=1)).float(),aux

def pieces(kind,texts):
    ids=[]
    if kind=='r214':
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file(str(base/'models/r13/xlmr/tokenizer.json'));tok.no_truncation();tok.no_padding()
        for i in range(0,len(texts),512):
            ids.extend(np.array(x.ids,'i4') for x in tok.encode_batch(texts[i:i+512],add_special_tokens=False))
    else:
        sp=spm.SentencePieceProcessor(model_file=str(pt.folder/'spm.model'))
        for i in range(0,len(texts),512):
            ids.extend(np.array(x,'i4') for x in sp.encode(texts[i:i+512],out_type=int,num_threads=3))
    return ids

WIN=320

def win_batch(kind,seq,idx,locations,edits=None):
    first=0 if kind=='r214' else 1
    t=np.full((len(idx),WIN),1-first,'i8')
    where=np.full_like(t,-100)
    t[:,0]=first
    for j,(i,b) in enumerate(zip(idx,locations)):
        row=seq[i]
        a=round(b*max(0,len(row)-WIN+2))
        end=min(WIN-2,len(row))
        t[j,1:1+end]=row[a:a+end]
        t[j,end+1]=2
        if edits is not None and i%3!=1:
            where[j,1:1+end]=np.where(edits[i][a:a+end]>0,i%3,1)
    return torch.from_numpy(t).cuda(),torch.from_numpy(where).cuda() if edits is not None else None

@torch.inference_mode()
def win_scores(net,texts,deadline=lambda: None):
    seq=pieces(net.kind,texts)
    scores=np.empty((len(seq),3,3),'f')
    # Three views per document, sharing no signals with other documents.
    for start in range(0,len(seq),6):
        deadline()
        ii=np.arange(start,min(len(seq),start+6))
        t,_=win_batch(net.kind,seq,ii.repeat(3),np.tile([0,.5,1.],len(ii)))
        v,_=net(t)
        scores[ii]=v.cpu().numpy().reshape(-1,3,3)
    assert np.isfinite(scores).all()
    return scores

def win_model(kind):
    net=Window(kind).float().cuda()
    path=out/(kind+'.safetensors')
    if not path.exists():raise FileNotFoundError(path)
    state=load_file(str(path))
    assert set(state)=={k for k,v in net.named_parameters() if v.requires_grad}
    net.load_state_dict(state,strict=False)
    return net.eval()

def bag_model(kind):
    net=win_model('r214' if kind=='r221' else 'r215')
    path=out/(kind+'.safetensors')
    if not path.exists():raise FileNotFoundError(path)
    net.load_state_dict(load_file(str(path)),strict=False)
    return net.eval()
