"""Shared candidate features for Services and v11 inference."""
import json,re
import numpy as np
from collections import defaultdict
from solve_v7 import unlabeled
from guard import check_rows
import intent11
from dialog9 import _align,TAG,ESC,NUM
def plain(t):
    return ' '.join(NUM.sub(' число ', ESC.sub(' ',t)).lower().replace('ё','е').split())
def contexts(rows,d):
    assert not any('target' in r for r in rows.values())
    texts=['']*len(d[0]);by=defaultdict(list)
    for i,k in enumerate(d[0]):by[k].append(i)
    for k,ids in by.items():
        ms=json.loads(rows[k]['payload'])
        turns=[(m['side'],TAG.sub(lambda m:' '*len(m[0]),m['text'] or '')) for m in ms]
        def message(z):
            s,t=turns[z]
            return ('Продавец: ' if s else 'Клиент: ')+plain(t)
        for i,j,a,b in _align(turns,ids,d[1]):
            t=turns[j][1]
            assert not turns[j][0] and t[a:b]==d[1][i]
            left=plain(t[:a])[-90:]; right=plain(t[b:])[:90]
            unit=re.sub('[0-9., ]','',str(d[1][i]).lower())
            prev=' '.join(message(z) for z in range(max(j-2,0),j))[-110:]
            nxt=' '.join(message(z) for z in range(j+1,min(j+3,len(ms))))[:100]
            texts[i]=f'Клиент: {left} СУММА {unit} {right}. До: {prev}. После: {nxt}'
    return texts

def suggest(full,idx,p,base):
    by=defaultdict(list)
    for i in idx:
        if np.isfinite(p[i]):by[full[0][i]].append(i)
    out={n:base.copy() for n in ('confirm_add','confirm_veto','specific','two_votes')}
    for k,indices in by.items():
        def vote(i):return float(np.mean(full[3][i]))
        j=max(indices,key=lambda i:.70*vote(i)+.30*p[i])
        raw=str(full[1][j])
        if base[k]=='NONE':
            if vote(j)>=.18 and p[j]>=.5:out['confirm_add'][k]=raw
            if vote(j)>=.10 and p[j]>=.7:out['specific'][k]=raw
            if vote(j)>=.15 and p[j]>=.35 and max(full[3][j])>.7:out['two_votes'][k]=raw
        elif any(full[1][i]==base[k] for i in indices) and max(p[indices])<.055 and max(map(vote,indices))<.45:
            out['confirm_veto'][k]='NONE'
    return out

def infer11(train,rows,d,x,base):
    if any('target' in r for r in rows.values()):
        raise ValueError('query rows must be unlabeled')
    if train.keys()&rows.keys() or {r['payload'] for r in train.values()}&{r['payload'] for r in rows.values()}:
        raise ValueError('train/query overlap')
    check_rows(rows,base)
    full=tuple(np.concatenate([a,b]) for a,b in zip(d,x))
    texts=contexts(unlabeled(train),d)+contexts(rows,x)
    probs=intent11.score(train,rows,full,texts)
    ids=[i for i in range(len(d[0]),len(full[0])) if rows[full[0][i]]['vertical']=='Services'
         and texts[i] and re.search(r'\d',str(full[1][i]))]
    out=suggest(full,ids,probs,base)['confirm_add']
    return check_rows(rows,out)
