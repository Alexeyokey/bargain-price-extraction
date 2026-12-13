"""Independent view of each amount with original source, scale and reply."""
import re,json,sys
from pathlib import Path
import numpy as np
from amounts import amount
from solve import pattern,DATA,PRICE
from pipeline import datasets,splits
from selection import load
from solve_v7 import validate,NAMES
from special9 import ESC,MASK,clean

ROOT=Path(__file__).resolve().parent
def relation(value,others):
    if not value or not others:return 'нет'
    q=next((x for x in reversed(others) if x>0),0)
    if not q:return 'нет'
    r=value/q
    if r<.01:r*=1000
    if r>100:r/=1000
    if abs(r-1)<1e-6:return 'та же'
    if r>3 or r<.33:return 'другой порядок'
    return 'выше' if r>1 else 'ниже'

def seq(rows,rx,train=False):
    for k,r in rows.items():
        msgs=json.loads(r['payload'])
        txt=[m['text'] or '' for m in msgs]
        turns=[]
        for i,m in enumerate(msgs):
            if not turns or turns[-1][0]!=m['side']:
                turns.append([m['side'],[]])
            turns[-1][1].append(i)
        def merged(ids):
            return clean(' '.join(txt[i] for i in ids))
        seller=[];buyer=[]
        for t,(side,ids) in enumerate(turns):
            if side:
                seller.extend(amount(x[0]) for x in re.finditer(PRICE,merged(ids),re.I))
                continue
            before=merged(turns[t-1][1]) if t else ''
            after=merged(turns[t+1][1]) if t+1<len(turns) else ''
            for j,i in enumerate(ids):
                text=txt[i]
                masked=MASK.sub(lambda m:'#'*len(m[0]),text)
                for x in rx.finditer(masked):
                    token=x[0]
                    fake=any(m.start()<x.end() and m.end()>x.start() for m in ESC.finditer(text))
                    if train and fake:continue
                    value=amount(token)
                    l=clean(merged(ids[:j])+' '+text[:x.start()])[-100:]
                    h=clean(text[x.end():]+' '+merged(ids[j+1:]))[:100]
                    val=relation(value,seller)
                    other=relation(value,buyer)
                    if not fake:buyer.append(value)
                    s=(f"{r['vertical']} [SEP] Продавец: {before[-100:]} [SEP] "
                       f"Покупатель: {l} [ {token} ] {h} [SEP] Ответ: {after[:105]} "
                       f"[SEP] Сумма продавца: {val}. Прошлая ставка: {other}.")
                    positive=False
                    if train:
                        g=r['target']
                        # If boundaries were split, supervise the numeric anchor of
                        # the gold only when an original occurrence starts there.
                        positive=g!='NONE' and (token==g or (text.startswith(g,x.start()) and
                            len(token)<len(g) and re.search(r'\d',token) is not None and not g[len(token)].isdigit()))
                    yield k,token,s,int(positive),fake

def run(name='final'):
    from neural import fit_predict
    tr,va,te=datasets()
    if name=='final':a,b=tr,{**va,**te}
    else:a,b=list(splits(tr))[int(name)]
    rx=pattern(a)
    block=load([name],NAMES+['large42:2' if name=='final' else 'nn42:2'])
    validate(b,rx,block)
    train=list(seq(a,rx,True));target=list(seq(b,rx))
    assert [(r[0],r[1]) for r in target]==list(zip(*block[:2]))
    print('training',len(train),sum(r[3] for r in train),len(target),flush=True)
    scores=fit_predict([x[2] for x in train],[x[3] for x in train],[x[2] for x in target],
                         DATA/'labse',seed=109,epochs=2,batch=16)
    scores[:,[r[4] for r in target]]=0.
    assert np.isfinite(scores).all()
    np.savez_compressed(ROOT/f'turns_{name}.npz',keys=block[0],raw=block[1],proba=scores)
if __name__=='__main__':run(*sys.argv[1:])
