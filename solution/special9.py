"""Fine-tune a price-in-context classifier for service negotiation."""
import re, json, sys, hashlib
from pathlib import Path
import numpy as np
from pipeline import datasets,splits
from solve import pattern,DATA
from solve_v7 import validate, NAMES
from selection import load

HERE=Path(__file__).resolve().parent
ESC=re.compile(r'\\u[\da-fA-F]{4}')
MASK=re.compile(r'<[^>]*>')
def clean(t):
    return ' '.join(ESC.sub(' ', MASK.sub(' _ ',t)).split())

def samples(rows,regex,training):
    for k,r in rows.items():
        svc=r['vertical']=='Services'
        if not svc and not training:continue
        # A small deterministic sample of auxiliary-domain dialogues prevents role drift.
        if not svc and int(hashlib.sha256(r['payload'].encode()).hexdigest()[:8],16)%9:continue
        ms=json.loads(r['payload'])
        turns=[]
        for i,m in enumerate(ms):
            t=m['text'] or ''
            if not turns or turns[-1][0]!=m['side']:
                turns.append([m['side'],[]])
            turns[-1][1].append((i,t))
        for j,(seller,bundle) in enumerate(turns):
            if seller:continue
            def context(idx):
                return clean(' '.join(t for _,t in turns[idx][1])) if 0<=idx<len(turns) else ''
            left=context(j-1)[-110:]
            right=context(j+1)[:130]
            for z,(i,t) in enumerate(bundle):
                masked=MASK.sub(lambda m:'#'*len(m[0]),t)
                for x in regex.finditer(masked):
                    raw=x.group()
                    fake=any(m.start()<x.end() and m.end()>x.start() for m in ESC.finditer(t))
                    if training and fake:continue
                    if training and svc and r['target']=='NONE':
                        # Uniform thinning of negative dialogues. Keep all competing amounts in positives.
                        if int(hashlib.sha256(r['payload'].encode()).hexdigest()[:8],16)%2:continue
                    prefix=clean(' '.join([u for _,u in bundle[:z]]+[t[:x.start()]]))[-95:]
                    suffix=clean(' '.join([t[x.end():]]+[u for _,u in bundle[z+1:]]))[:95]
                    role='Услуги' if svc else r['vertical']
                    seq=f'{role}. Покупатель: {prefix} >>> {raw} <<< {suffix} [SEP] Продавец до: {left} [SEP] Продавец после: {right}'
                    yield k,raw,seq,fake

def run(which):
    from neural import fit_predict
    tr,va,te=datasets()
    jobs=list(enumerate(splits(tr)))+[('final',(tr,{**va,**te}))]
    for i,(a,b) in jobs:
        if str(i) not in which:continue
        rx=pattern(a)
        block=load([i],NAMES+(['large42:2'] if i=='final' else ['nn42:2']))
        validate(b,rx,block)
        train=list(samples(a,rx,True))
        test=list(samples(b,rx,False))
        selected=[j for j,k in enumerate(block[0]) if b[k]['vertical']=='Services']
        assert list(zip(block[0][selected],block[1][selected]))==[r[:2] for r in test]
        labels=[int(a[k]['target']==s) for k,s,_,_ in train]
        print('fold',i,'train',len(labels),'positive',sum(labels),'eval',len(test),flush=True)
        scores=fit_predict([x[2] for x in train],labels,[x[2] for x in test],
                           DATA/'labse',seed=91,epochs=2,batch=16)
        scores[:,[r[3] for r in test]]=0.
        assert np.isfinite(scores).all()
        np.savez_compressed(HERE/f'service_{i}.npz',keys=block[0][selected],raw=block[1][selected],proba=scores)
        print('saved',i,flush=True)

if __name__=='__main__':run(sys.argv[1:] or ['0','1','2','3','4','final'])
