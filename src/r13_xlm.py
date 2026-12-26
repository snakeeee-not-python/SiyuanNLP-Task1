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
from transformers import XLMRobertaModel
pt=SimpleNamespace(folder=ROOT/'models/r13/xlmr')
class Editor(nn.Module):
    def __init__(self):
        super().__init__()
        net=XLMRobertaModel.from_pretrained(pt.folder,add_pooling_layer=False,use_safetensors=True,local_files_only=True)
        self.embed=net.embeddings.requires_grad_(False)
        self.layers=net.encoder.layer
        self.head=nn.Sequential(nn.LayerNorm(1536),nn.Dropout(.13),nn.Linear(1536,1))
    def forward(self,ids):
        valid=ids.ne(1); x=self.embed(ids).float()
        mask=valid[:,None,None,:];b,n=ids.shape
        for mod in self.layers:
            att=mod.attention.self
            def split(proj):return proj(x).view(b,n,12,64).transpose(1,2)
            y=F.scaled_dot_product_attention(split(att.query),split(att.key),split(att.value),attn_mask=mask,
                    dropout_p=.05 if self.training else 0.)
            y=mod.attention.output(y.transpose(1,2).reshape(b,n,768),x)
            x=mod.output(mod.intermediate(y),y)
        mean=(x.float()*valid[:,:,None]).sum(1)/valid.sum(-1,keepdim=True)
        return self.head(torch.cat([x[:,0,:].float(),mean],1)).float().flatten()
