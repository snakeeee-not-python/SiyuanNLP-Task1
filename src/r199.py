import os, sys, math, time, json, re, gc, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
log = print
base=ROOT
root=base/'runs/r105'
out=root/'day199'
TOPICS=[
 ('A passage from a novel about fictional characters, their thoughts, actions and feelings.',
  'Literary fiction with dialogue, a narrator and the events of a story.',
  'A scene in a short story or a work of imaginative prose.'),
 ('A news article about public events and statements by people or officials.',
  'A journalist reports current affairs or events in a city or country.',
  'A newspaper report, news coverage or interview.'),
 ('A scientific publication presenting the results of research.',
  'An academic paper on a scholarly subject with methods and findings.',
  'An analysis or a technical discussion in a journal.'),
 ('An encyclopedic entry explaining historical or geographical facts.',
  'A factual reference article, including names, places and dates.',
  'An informative description of a person, place or thing.'),
 ('An online advertisement for a product or service.',
  'A commercial web page, shopping guide or promotional article.',
  'An article advising readers what to buy, do or use.'),
 ('A personal blog article or a discussion on a website.',
  'An opinion essay or a review about everyday life and society.',
  'An online post, tutorial or discussion with practical information.')]

def topical_model(device):
    import torch
    from tokenizers import Tokenizer
    from transformers import BertModel,BertConfig
    from safetensors.torch import load_file
    folder=base/'models/e5-small'
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    tok.enable_truncation(max_length=256);tok.no_padding()
    cfg=BertConfig.from_json_file(str(folder/'config.json'))
    net=BertModel(cfg,add_pooling_layer=False)
    missing,extra=net.load_state_dict(load_file(str(folder/'model.safetensors')),strict=False)
    assert not missing and all(k.startswith(('embeddings.position_ids','pooler.')) for k in extra)
    net.to(device).eval()
    @torch.inference_mode()
    def embed(text):
        seq=[v.ids for v in tok.encode_batch(text)]
        t=np.zeros((len(seq),max(map(len,seq))),dtype='i8')
        for j,u in enumerate(seq):t[j,:len(u)]=u
        x=torch.from_numpy(t).to(device)
        ok=x.ne(0)
        z=net(input_ids=x,attention_mask=ok.long()).last_hidden_state
        return torch.nn.functional.normalize((z*ok.unsqueeze(-1)).sum(1),dim=1)
    q=embed(['query: '+s for g in TOPICS for s in g]).reshape(len(TOPICS),3,-1).mean(1)
    def score(texts,bs=24):
        result=[]
        for j in range(0,len(texts),bs):
            v=embed(['passage: '+s[:8000] for s in texts[j:j+bs]])
            result.append((v@q.T).cpu().numpy())
        return np.vstack(result)
    return score
