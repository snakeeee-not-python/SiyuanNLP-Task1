import os, sys, math, time, json, re, gc, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
log = print
from predict198 import marks
def cues(texts):
    # Unicode scripts and direct speech are inferred from the individual text.
    return np.asarray([(len(re.findall('[\u0400-\u052f]',s))>.2*len(s),
        len(re.findall('[\u0600-\u06ff]',s))>.2*len(s),
        len(re.findall(r'[«»“”„"「」]|(?:^|\s)[—–-]\s',s))>=4,
        len(re.findall('[\u4e00-\u9fff]',s))>.2*len(s)) for s in texts],dtype=bool)

def voice(texts):
    # Fixed dialogue and personal narration markers, not a lookup of genre metadata.
    pron=set(('i me my mine we our he him his she her hers you your '
        'я мне меня мой мы наш ты тебя он его ему она её ее ей они их себя вы '
        'yo me mi nosotros él ella tú te tu su le se lo sus '
        'je mon ma moi tu te il lui elle son sa ses nous vous ils elles '
        'ich mein mir mich wir uns du dir dich er ihm ihn sie ihr sich sein seine '
        'eu me meu minha ele ela você te sua seu lhe nós '
        'أنا هو هي نحن أنت أنتِ هم له لها لي منه منها كان كانت').split())
    say=set(('said asked replied cried shouted whispered thought looked knew '
        'сказал сказала спросил спросила ответил ответила подумал подумала вдруг было был была '
        'dijo preguntó respondió pensó miró tenía estaba '
        'dit répondit demanda murmura était avait regarda '
        'sagte fragte antwortete sah dachte hatte war wollte '
        'disse perguntou respondeu pensou olhou tinha estava '
        'قال قالت سأل سألت أجاب أجابت').split())
    dest=[]
    for s in texts:
        tok=re.findall(r'[^\W\d_]+',s.lower())
        qty=max(1,len(tok));n=max(1,len(s))
        person=sum(t in pron for t in tok)+len(re.findall('[我你他她]',s))
        verb=sum(t in say for t in tok)+len(re.findall('[说答问喊]',s))
        multi=len(re.findall(r'(?:^|\s)[—–-]\s|[«»“”„"「」]',s))
        direct=len(re.findall(r'(?:^|[.!?…]\s*)[—–-]\s|[.!?…][“”"»]|[!?] +[—–-]',s))
        person/=max(qty,n/5)
        verb/=max(qty,n/5)
        dest.append([person,verb,multi*1000/n,direct,len(re.findall('[!?？！؟]',s))*1000/n,
                     len(re.findall(r'\d',s))*1000/n])
    return np.asarray(dest)

def style_amount(v):
    person,verb,quote,direct,express,number=v.T
    # Estimate a continuous weight so a single quotation cannot switch on fiction handling.
    a=np.minimum(person/.08,1)
    b=np.minimum(verb/.016,1)
    q=np.minimum(quote/8,1)
    e=np.minimum(express/3,1)
    return np.clip((a+b+q+e+.5*np.minimum(direct/2,1)-1.25)/2.,0,1)*np.clip(1.2-number/18,.2,1)

def narrative(topics):
    return topics[:,0]>topics[:,1:].max(1)

def parts(z):
    p=(z['r145']+z['r146'])/2
    t=z['r207'];b=z['r211'];x=z['r214']
    return p,t,b,x

def candidates(z,c,top,flag):
    p,t,b,x=parts(z)
    cy,ar,speech,zh=c.T
    story=narrative(top)
    pro=(2*p+t+b+x)/5
    hr=.70*p+.15*b+.15*x
    def emit(key,g,h,margin=1.,extra=0.,protect=0.):
        hg=g[:,1]-g[:,0]
        rg=g[:,1]-g[:,2]
        decide=(hg>protect)&(rg+extra>0)
        s=h[:,2]-h[:,0]-margin
        v=np.where(decide,1,2*((s>0)|flag))
        return key,(v,s)
    def choose(q,w):
        return np.where(story[:,None],q,w)
    yield emit('R198',p,p)
    yield emit('static',pro,hr)
    yield emit('topic',pro,hr,.75+story)
    yield emit('dialog',pro,hr,.75+speech)
    yield emit('context',pro,hr,.75+.75*story+.5*speech)
    yield emit('script',pro,hr,.75+story,ar+cy*1.5,1.)
    yield emit('context-script',pro,hr,.75+.75*story+.5*speech,ar+cy*1.5,1.)
    # Discount the two encoders on narratives to avoid reading a novelist's deliberate
    # stylistic choices as proof of editing.
    anchor=.8*p+.2*x
    yield emit('dual',pro,choose(anchor,hr),.75+story,ar+cy*1.5,1.)
    yield emit('scaled',pro,choose(anchor,hr),.75+.75*story+.25*speech,ar+cy*1.5,1.)
    yield emit('low',pro,hr,.5+story,ar+cy*1.5,1.)
    yield emit('bias',pro,hr,.6+story+.5*cy-.25*ar,ar+cy*1.5,1.)
    yield emit('bias2',pro,hr,.5+.8*story+.75*cy,ar+cy*1.5,1.)

    if 'r208' not in z:return
    tail=z['r208']
    g=pro+.2*tail
    h=.8*hr+.2*tail
    m=.5+.8*story+.75*cy
    e=ar+cy*1.5
    yield emit('R216',g,h,m,e,1.)
    yield emit('no-e5',g,h,.5+.8*speech+.75*cy,e,1.)
    yield emit('no-adj',g,h)
    yield emit('prose',g,h,.5+.8*speech+.5*story+.5*cy,e,1.)
    yield emit('balanced',g,h,.5+.6*speech+.6*story+.5*cy,e,1.5)
    yield emit('literature',g,h,.4+1.25*speech+.4*story+.5*cy,e,1.)
    if 'r215' not in z:return
    y=z['r215']
    gy=g+.20*y
    hy=.6*p+.15*tail+.25*(x+b+y)/3
    yield emit('R215-mid',gy,hy,m,e,1.)
    yield emit('R215-dialog',gy,hy,.5+speech+.5*cy,e,1.)
    yield emit('R215-narr',gy,hy,.5+speech+.5*story+.5*cy,e,1.)
    yield emit('R215-script',np.where(cy[:,None],gy,g),hy,.5+speech+.5*story+.5*cy,e,1.)
    yield emit('mixed-ends',g,.5*p+.25*(t+tail)/2+.25*(x+y)/2,.5+speech+.5*cy,e,1.)

SIGNATURES={
    'r224':'c5b771b570958880423d79baea7f96f43aa0b8d90ac50ca48ab37803382ec5bb',
    'r221':'ae5a503c0789b2bae216f08092f236eabae6904389fdff7a1c2d30597b1e263b',
    'r222':'d2d9d8ecd7c82c80ca37f621868c5cc4bb300cd7b164d472164d0daf599b931c',
    'r220':'d29304df149139b9c0ff18452f014515b531da05d08994ec05e72e561d0abed0',
    'r207':'2db18d209fe72dee3fd4fe2665aea3860be899d2cd7acdd05b0d6a39b276d449',
    'r208':'cd41d4e5b69c6fadd34c7341f86888ff5338710ed5b76c7f2fc83f7225ffe5f1',
    'r211':'59585d47da079b7c78694b2cf5cdc1a7c295ce0bc644d8a519a94837ff097494',
    'r214':'71d0a6910dd9afeddcb57f3db6ff8838898d704ebd809be513642f51d7ec4fe7',
}

def small_readers(texts,keys):
    import r199_enc as e
    from predict145 import torch,load_file,digest
    z={}
    with torch.inference_mode():
        for k in keys:
            ck=e.out/(k+'.safetensors')
            if not ck.is_file():raise FileNotFoundError(ck)
            if k in SIGNATURES and digest(ck)!=SIGNATURES[k]:raise ValueError(k)
            if k=='r211':
                net=e.Detector().float()
                state=load_file(str(ck))
                assert set(state)=={k for k,v in net.named_parameters() if v.requires_grad}
                net.load_state_dict(state,strict=False)
                net.cuda().eval()
                sp=e.spm.SentencePieceProcessor(model_file=str(e.pt.folder/'spm.model'))
                buf=[]
                for v in sp.encode(texts,out_type=int,num_threads=3):
                    if len(v)>382:v=v[:230]+[2]+v[-151:]
                    buf.append(np.asarray([1]+v+[2],'i4'))
                z[k]=np.vstack([net(e.batch(buf,range(j,min(j+12,len(buf))))).cpu().numpy() for j in range(0,len(texts),12)])
            elif k in ('r214','r215','r217','r218','r221','r222'):
                kind={'r217':'r214','r218':'r215','r221':'r214','r222':'r215'}.get(k,k)
                net=e.Window(kind).float()
                state=load_file(str(ck))
                assert set(state)=={k for k,v in net.named_parameters() if v.requires_grad}
                net.load_state_dict(state,strict=False)
                net.cuda().eval()
                z[k]=e.win_scores(net,texts,deadline=lambda:None).mean(1)
            else:raise KeyError(k)
            del net,state
            gc.collect();torch.cuda.empty_cache()
    return z

def shortlist(z,c,top,voice_score,flag,language=None):
    p,t,b,x=parts(z)
    cy,ar,sp,zh=c.T
    story=narrative(top)
    g=(2*p+t+b+x+z['r208'])/5
    h=.56*p+.12*(b+x)+.2*z['r208']
    def gap(u):return u[:,2]-u[:,0]
    def calc(key,v,s):
        gen=(v[:,1]-v[:,0]>1)&(v[:,1]-v[:,2]+ar+cy*1.5>0)
        return key,(np.where(gen,1,2*((s>0)|flag)),s)
    raw=gap(h)
    mar=.5+.8*story+.75*cy
    s=raw-mar
    yield calc('R216',g,s)
    if 'r220' not in z:return
    voice=voice_score
    corr=(gap(z['r220'])-gap(z['r145']))
    fixed=raw-.5-.75*cy
    prose=fixed-1.25*voice-.25*story
    yield calc('R220res',g,s+.18*corr)
    yield calc('R223',g,prose+.2*corr)
    yield calc('swap',g,prose+.28*corr)
    yield calc('speech',g,fixed-.5*sp-voice+.2*corr)
    yield calc('R223lite',g,fixed-1.5*voice+.2*corr)
    yield calc('article',g,fixed-np.maximum(voice*1.5,story*.8)+.2*corr)
    yield calc('script',g,raw-.5-.5*cy-.75*voice-.5*sp-.5*story+.2*corr)
    yield calc('less',g,prose+.2*corr+.25)
    yield calc('no-q4',g+.2*(z['r220']-z['r145']),prose+.28*corr)
    g2=g+.2*(z['r220']-z['r145'])
    f=prose+.25*corr
    yield calc('R226',g2,f)
    yield calc('R226-flex',g2,f+.25-.75*sp)
    yield calc('R226-prose',g2,f-.5*sp)
    yield calc('R226-s',g2,f+.25*(~sp))
    if 'r224' in z:
        delta=z['r224']-z['r146']
        gr=g2+.2*delta
        for label,j,k in [('anchor',g2,.15),('sparse',gr,.20),('twin',g+.1*(delta+z['r220']-z['r145']),.12)]:
            score=prose+.2*corr+k*gap(delta)
            yield calc(label,j,score)
            yield calc(label+'-quote',j,score-.5*sp+.2)
            yield calc(label+'-dialog',j,score-.5*sp)
            yield calc(label+'-open',j,score+.25)
    if 'r221' not in z:return
    for k,q in [('r221','r214'),('r222','r211')]:
        if k not in z:continue
        diff=gap(z[k])-gap(z[q])
        yield calc('res'+k,g,prose+.2*corr+.12*diff)
        yield calc('add'+k,g,prose+.2*corr+.1*gap(z[k]))
        yield calc('rep'+k,g+.2*(z[k]-z[q]),prose+.2*corr+.12*diff)
        yield calc('nov'+k,g,prose+.2*corr+.12*diff-.5*sp)

    if language is None:return
    seen=np.isin(language,['ar','zh','en','fr','de','pt'])&~cy
    # On supported languages use a head trained with the same three views as inference.
    # For other scripts prefer the reader trained on partial edits.
    key_score=prose+.2*corr+.12*(gap(z['r221'])-gap(x))
    gate=np.where(seen[:,None],g,g2)
    newscore=f
    d=np.where(seen,key_score,newscore)
    yield calc('R227',gate,d)
    yield calc('R227-prose',gate,d-.25*sp*seen)
    yield calc('R227-open',gate,d+.25*(~sp)*seen-.25*sp*seen)
    if 'r224' in z:
        dp=gap(z['r224'])-gap(z['r146'])
        yield calc('R228',gate,d+.15*dp)
        yield calc('R228-unknown',gate,d+.15*dp*~seen)
        yield calc('R228-sparse',np.where(seen[:,None],g,gr),d+.15*dp*~seen)
        yield calc('R228-combo',gate,d+.15*dp-.25*sp*seen)
