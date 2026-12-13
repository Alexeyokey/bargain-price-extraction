"""Independent interventions for service chats. No evaluation targets accepted."""
import numpy as np
from pathlib import Path
from scipy.special import expit,logit
from selection import choose
from intent import adjust
from config import THRESHOLDS
from boundary import refine
from negotiation import revise
from guard import check_rows
import segments
ROOT=Path(__file__).resolve().parent

# Keep existing selected prices unless an independent signal supports a change.
# Each intervention is evaluated separately and is identical for all folds.
RUNS={
    'direct':(0.,0.,(1,0,0,0),'both'),
    'quantity':(0.,0.,(0,1,0,0),'both'),
    'quote':(0.,0.,(0,0,1,0),'both'),
    'response':(0.,0.,(0,0,0,1),'both'),
    'semantic':(0.,0.,(.75,)*4,'both'),
    'dialog':(0.,.22,(0,)*4,'both'),
    'special20':(.20,0.,(0,)*4,'both'),
    'special40':(.40,0.,(0,)*4,'both'),
    'special60':(.60,0.,(0,)*4,'both'),
    'special40-veto':(.40,0.,(0,)*4,'veto'),
    'special40-bid':(.40,0.,(0,)*4,'bid'),
    'special40-confirm':(.40,0.,(0,)*4,'confirm'),
    'special40-roles':(.40,0.,(.65,)*4,'both'),
    'three':(.35,.15,(.5,)*4,'both'),
    'three-confirm':(.35,.15,(.5,)*4,'confirm'),
}
def specialist(i,data):
    with np.load(ROOT/f'service_{i}.npz') as c:
        if not all(np.array_equal(c[n],x) for n,x in zip(['keys','raw'],data)):
            raise ValueError('specialist candidate order')
        p=c['proba'][1].astype(float)
        # 50% subsampling of all-negative service dialogues. A partial prior correction
        # keeps competing offers in positive dialogues, which were not thinned.
        return expit(logit(np.clip(p,1e-6,1-1e-6))-np.log(1.7))

def decide(rows,data,control,edge,extra,names):
    keys,raw,val,probs=data
    assert set(control)==set(rows)
    assert all(r['vertical']=='Services' for r in rows.values())
    assert all('target' not in r for r in rows.values())
    base=probs.mean(axis=1)
    delta=adjust(rows,data)
    result={}
    for name in names:
        w,d,coef,mode=RUNS[name]
        averaged=(1-w-d)*base
        if w:averaged+=w*extra['special']
        if d:averaged+=d*extra['dialog']
        adjustment=delta.copy()
        if any(coef):adjustment+=np.clip(extra['signals']@coef,-2.,2.)
        score=expit(logit(np.clip(averaged,1e-6,1-1e-6))+adjustment)
        out=choose(rows,(keys,raw,val,score[:,None]),[1],THRESHOLDS)
        proposed=revise(rows,(keys,raw,val,averaged),refine(rows,out))
        changed={}
        by={}
        for i,k in enumerate(keys):
            if k not in by or score[i]>score[by[k]]:by[k]=i
        for k,r in rows.items():
            old=control[k]; new=proposed[k]
            if new==old:continue
            if mode=='veto' and (old=='NONE' or new!='NONE'):continue
            if mode=='bid' and (new=='NONE' or old!='NONE'):continue
            if mode=='confirm':
                if k not in by:continue
                j=by[k]
                if new=='NONE' and (extra['special'][j]>.08 or score[j]>.25):continue
                if new!='NONE' and (extra['special'][j]<.75 or score[j]<.46):continue
            # The service experiment cannot replace a v7 reranked amount
            # merely because that earlier decision is not part of this stage.
            if old!='NONE' and new!='NONE':
                if not w or k not in by or extra['special'][by[k]]<.75:continue
            changed[k]=new
        sub={k:rows[k] for k in changed}
        y=dict(control)
        y.update(segments.apply(edge,sub,changed))
        result[name]=check_rows(rows,y)
    return result

def features(i,rows,data,names,train=None,train_data=None):
    extra={}
    if any(RUNS[n][0] for n in names):extra['special']=specialist(i,data)
    if any(RUNS[n][1] for n in names):
        import dialog9
        model=dialog9.fit(train,train_data)
        extra['dialog']=np.asarray(dialog9.apply(model,rows,data),dtype=float)
    if any(any(RUNS[n][2]) for n in names):
        import service9
        extra['signals']=np.asarray(service9.signals(rows,data),dtype=float)
    for k,v in extra.items():
        if v.shape!=((len(data[0]),4) if k=='signals' else (len(data[0]),)) or not np.isfinite(v).all():
            raise ValueError('invalid extra feature '+k)
    return extra
