import os, sys, math, time, json, re, gc, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
log = print
def tiled(texts):
    import r199_enc as e
    from r240_span import dense
    from predict212 import SIGNATURES
    from predict145 import digest
    for key in ['r214','r221']:
        if digest(e.out/(key+'.safetensors'))!=SIGNATURES[key]:raise ValueError(key)
    return dense(e.bag_model('r221'),e.pieces('r214',texts),320,deadline=lambda:None)['logits'][:,:3]

def curve_shift(x,state):
    """Portable transfer head on frozen single-document statistics."""
    if not np.isfinite(x).all():raise ValueError('nonfinite trajectory')
    def branch(x,stem):
        a=((x.astype('d')-state[stem+'mu'])/state[stem+'std']).clip(-4.,4.)
        w=state[stem+'linear']
        lin=w[0]+a@w[1:]
        tr=np.full(len(a),state[stem+'bias'][0])
        nodes=state[stem+'nodes']
        edges=state[stem+'edges'];ix=np.arange(len(a))
        for lo,hi in zip(edges,edges[1:]):
            tab=nodes[lo:hi];ind=np.zeros(len(a),int)
            for k in range(len(tab)+1):
                n=tab[ind];leaf=n[:,4]>0
                if leaf.all():break
                ind=np.where(leaf,ind,np.where(a[ix,n[:,0].astype(int)]<=n[:,1],n[:,2],n[:,3])).astype(int)
            else:raise ValueError('invalid tree')
            tr+=n[:,5]
        return lin+tr
    return .5*(branch(x,'large')-branch(x[:,state['cols']],'small'))

def compare(v,s,flag,z,u4,u8):
    def delta(u,k):
        return u-(z[k][:,2]-z[k][:,0])
    a=delta(u4,'r145');b=delta(u8,'r146')
    # Only changes agreed in direction. Cap to the smaller magnitude.
    mod=.15*np.where((a>0)&(b>0),np.minimum(a,b),np.where((a<0)&(b<0),np.maximum(a,b),0.))
    return np.where(v==1,1,2*((s+mod>0)|flag))

HASHES={'r255':'4b8f03e136984f103fd242f7c47e983d367765f2122bdd6e4ef492b10793b13e',
        'r302':'99e5a052839b35415eaf05c5a7ce8cc4830b7ee75ad415f96552bbb54c45b0f8',
        'r245':'44a23fd3abf05ed1a8130d22e9abed18f5eb2c8ee1e43dc8b82ee912afde2bcd',
        'r248':'e710e7cbc16daa4914606ba93cf8d9d6db1939f2ef9e1e4ecccfe24d7f8ab156'}

GATE_DIGEST={'4':'cd2d03dd901d9e00623f4a8d752609188b6ab1ee837bb502e1f68a1d2bb60936',
            '8':'80dedcf5a6e1a0fc55e73ef8aed049e221d8e902e15a739f50ae3a9289f3f437',
            '48':'5b86e4183e770f47bd118dd7ee9008428e54a1aac7b13456d15f205208b13ed8'}

def review_prose(texts,z,topics,ll,c,root):
    import r199_enc as e
    from r240_span import tiledeb,getdeb
    from predict145 import digest,load_file
    from predict212 import narrative
    keep=np.isin(ll,['ar','de','en','fr','pt','zh'])&~c[:,0]&narrative(topics)
    rows=np.flatnonzero(keep)
    shift=np.zeros(len(texts))
    if not len(rows):return shift
    path=root/'day240/r276.safetensors'
    if digest(path)!='7c9a429fbc9d98b9762d27e6d63df5f0edacdeb05125ea28c5dd0f8e8a842861':raise ValueError('R276 hash')
    net=getdeb()
    net.requires_grad_(False);net.net.encoder.layer[-3:].requires_grad_(True)
    net.head.requires_grad_(True);net.pick.requires_grad_(True)
    state=load_file(str(path))
    if set(state)!={k for k,v in net.named_parameters() if v.requires_grad}:raise ValueError('R276 parameters')
    net.load_state_dict(state,strict=False)
    sp=e.spm.SentencePieceProcessor(model_file=str(e.pt.folder/'spm.model'))
    seq=sp.encode([texts[j] for j in rows],out_type=int,num_threads=3)
    u=tiledeb(net,seq,deadline=lambda:None)['logits'].astype(float)
    diff=u-z['r211'][rows]
    shift[rows]=.12*(diff[:,2]-diff[:,0])
    return shift
def generation_gate(z,c,topic,voice,langs,shift):
    from predict212 import narrative
    cy,ar=c[:,0],c[:,1]
    known=np.isin(langs,['ar','de','en','fr','pt','zh'])&~cy
    g=(z['r145']+z['r146']+z['r207']+z['r211']+z['r214']+z['r208'])/5
    g+=.2*(~known)[:,None]*(z['r220']-z['r145'])
    pair=np.column_stack((g[:,1]-g[:,0]-1,g[:,1]-g[:,2]+ar+1.5*cy))
    return pair+.25*(shift*(1.-np.maximum(narrative(topic),voice)))[:,None]
def block_read(texts,eight,paths,mode):
    '''Layer-major inference. Load every block once per microbatch of documents.
    All adapters start from the same frozen causal prefix. Prefix readers use
    only the hidden states up to their own limit. Tail readers have a fresh start.
    '''
    from types import SimpleNamespace
    import gc,copy
    from predict145 import torch,reader,reader8,digest,load_file
    from predict198 import TOKENIZER,ROOT,WEIGHTS
    from predict212 import SIGNATURES
    from r142_run import layer,rms,masked,F
    from r240_extra import trajectory
    from tokenizers import Tokenizer
    import r199
    from predict269 import HASHES,GATE_DIGEST,curve_shift
    p=ROOT/'models/r13/q3base'
    assert digest(p/'tokenizer.json')==TOKENIZER
    tok=Tokenizer.from_file(str(p/'tokenizer.json'))
    ids=[t.ids for t in tok.encode_batch(texts,add_special_tokens=False)]
    n=len(ids)
    if not all(len(v)>0 for v in ids):raise ValueError('empty text')
    width=np.minimum(768,np.array(list(map(len,ids))))
    stream=torch.cuda.mem_get_info()[1]<18*2**30
    masks={'R299':'4','R299-8':'8','R299-dual':'48','R309':'48','R313':'48','R314':'48'}
    sizes=masks[mode]
    allstats=[];z={};new={}
    for k,tag,tail,key in [('r145','r245','r207','4'),('r146','r248','r208','8')]:
        if key=='4':b,nets=reader(p,[(paths[k],WEIGHTS[k])],stream)
        else:b,nets=reader8(eight,paths[k],WEIGHTS[k],stream)
        net=nets[0];start=net.depth-net.depth2
        heads={k:net};limits={k:768,tail:384,tag:640}
        if key=='4':
            limits['r220']=512
            if mode in ('R313','R314'):limits['r302']=640
            if mode=='R314':limits['r255']=640
        for label in list(limits)[1:]:
            model=copy.deepcopy(net)
            if label in HASHES:
                path=r199.root/'day240'/(label+'.safetensors')
                assert digest(path)==HASHES[label]
                model.head=torch.nn.Linear(model.head.in_features,1,device='cuda')
                model.lex[-1]=torch.nn.Linear(model.lex[-1].in_features,1,device='cuda')
                new[label]=np.empty(n,dtype='d')
            else:
                path=paths[label];assert digest(path)==SIGNATURES[label]
            model.load_state_dict(load_file(str(path),device='cpu'))
            heads[label]=model.eval()
        sizeset=np.argsort(-width,kind='stable')
        batch=8 if stream else 16
        stats=None
        log('R314 start',key,n)
        step=batch*int(os.environ.get('PUBLIC314_BLOCKS','8'))
        for offset in range(0,n,step):
            many=[]
            for j in range(offset,min(n,offset+step),batch):
                ix=sizeset[j:j+batch]
                size=len(ix);w=int((width[ix].max()+127)//128*128)
                pad=np.full((size,w),151643,np.int64)
                last=np.full((size,min(w,384)),151643,np.int64)
                for a,i in enumerate(ix):
                    pad[a,:width[i]]=ids[i][:768]
                    last[a,:min(width[i],384)]=ids[i][-384:]
                h=F.embedding(torch.from_numpy(pad).cuda(),b.emb)
                t=F.embedding(torch.from_numpy(last).cuda(),b.emb)
                many.append([ix,h,t])
            del h,t
            view=SimpleNamespace(rope=b.rope,blocks={})
            for i in range(net.depth):
                view.blocks.clear()
                view.blocks[i]=b.blocks[i]
                for item in many:
                    if i<start:
                        item[1]=layer(view,i,item[1])
                        item[2]=layer(view,i,item[2])
                    else:
                        if i==start:
                            item[1]={lab:item[2] if lab==tail else item[1][:,:length] for lab,length in limits.items()}
                            item[2]=None
                        for label,model in heads.items():
                            item[1][label]=layer(view,i,item[1][label],model.adapter[i-start])
            view.blocks.clear()
            for ix,hidden,_ in many:
                for label,model in heads.items():
                    v=rms(hidden.pop(label))
                    sizevec=torch.from_numpy(np.minimum(width[ix],limits[label])).cuda()
                    pos=torch.arange(v.size(1),device='cuda')[None,:]
                    ok=(pos<sizevec[:,None])&(pos>=(sizevec[:,None]//4).clamp_max(8))
                    logits=model.head(masked(v,ok))
                    if key=='4' or label==k:
                        local=model.lex(v)
                        if key=='4':logits=logits+.4*masked(local,ok)
                    if label in HASHES:
                        new[label][ix]=logits.flatten().cpu().numpy()
                    else:
                        logits=logits.float()
                        if label not in z:z[label]=np.empty((n,3),'d')
                        z[label][ix]=(logits-logits.mean(1,keepdim=True)).cpu().numpy()
                        if label==k and key in sizes:
                            feat=trajectory(model,v,local,ok,logits).cpu().numpy()
                            if stats is None:stats=np.empty((n,feat.shape[1]),'f')
                            stats[ix]=feat
                    del v
            del many
            if offset%(step*3)==0 or offset+step>=n:
                log('R314',key,min(n,offset+step),n,'peak',int(torch.cuda.max_memory_allocated()/2**20))
        if stats is not None:allstats.append(stats)
        new[k]=new.pop(tag)
        del view,model,heads,net,b,nets
        gc.collect();torch.cuda.empty_cache()
    gate=r199.root/'day240'/('gate'+sizes+'.npz')
    if digest(gate)!=GATE_DIGEST[sizes]:raise ValueError('Gate weights')
    with np.load(gate) as saved:new['gate']=curve_shift(np.column_stack(allstats),dict(saved))
    return z,new
