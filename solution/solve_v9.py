"""Reproducible v9 deployment. All new decisions are made on unlabeled rows."""
import argparse, json, hashlib
import numpy as np
from pathlib import Path
from solve_v7 import validate,unlabeled,subset,NAMES,train_base,fingerprint
from pipeline import datasets,splits
from selection import load,metric
from solve import pattern,save
from config import MODELS,WEIGHTS
from guard import verify,check_rows
from blend import predict
from policy9 import decide,features
import combined,segments,pair9,offers9
ROOT=Path(__file__).resolve().parent

def inputs(data,cfg,rows=None):
    if cfg.get('dual',False) not in (False,True,'services'):
        raise ValueError('bad seed mode')
    if cfg.get('dual',False):
        alt=load(['final'],NAMES+['large123:2'])
        if not all(np.array_equal(a,b) for a,b in zip(data[:3],alt[:3])):
            raise ValueError('seed candidate order')
        p=.5*(data[3]+alt[3])
        if cfg['dual']=='services':
            if rows is None:raise ValueError('vertical required for selective averaging')
            use=np.array([rows[k]['vertical']=='Services' for k in data[0]],dtype=bool)
            p=np.where(use[:,None],p,data[3])
        data=(*data[:3],p)
    if not cfg['turns']:return data
    with np.load(ROOT/'turns_final.npz') as f:
        if not all(np.array_equal(f[n],x) for n,x in zip(['keys','raw'],data)):
            raise ValueError('turn model candidate order')
        p=f['proba'][1]
    return (*data[:3],.80*data[3]+.20*p[:,None])

def service_fix(rows,data,old,edge,fold='final'):
    small={k:r for k,r in rows.items() if r['vertical']=='Services'}
    block=subset(data,small)
    base={k:old[k] for k in small}
    rules=['quantity','special40-bid']
    extra=features(fold,small,block,rules)
    proposed=decide(small,block,base,edge,extra,rules)
    budget=offers9.apply(small,block,base,edge,['estimate'])['estimate']
    out=dict(base)
    for k,y in base.items():
        if y=='NONE' and budget[k]==proposed['special40-bid'][k]:out[k]=budget[k]
        if y!='NONE' and proposed['quantity'][k]=='NONE':out[k]='NONE'
    return out

def train_models(train):
    blocks=[]
    for i,(a,b) in enumerate(splits(train)):
        if a.keys()&b.keys() or {r['payload'] for r in a.values()}&{r['payload'] for r in b.values()}:
            raise ValueError('non-disjoint groups')
        d=load([i],NAMES+['nn42:2'])
        validate(b,pattern(a),d)
        blocks.append(d)
    d=tuple(np.concatenate(x) for x in zip(*blocks))
    base=predict(unlabeled(train),d,WEIGHTS)
    import lease9
    return combined.fit(train,d,base),pair9.fit(train,d),lease9.fit(train)

def grammar(rows,data,pred,lease,cfg):
    import million9,lease9
    out=dict(pred)
    if cfg['million']:out=million9.apply(rows,data,out)
    if cfg['lease']:out=lease9.apply(lease,rows,out)
    return check_rows(rows,out)

def infer(rows,data,model,cfg):
    assert not any('target' in r for r in rows.values())
    v7,rank,lease=model
    data=inputs(data,cfg,rows)
    old=check_rows(rows,combined.apply(v7,rows,data,predict(rows,data,WEIGHTS)))
    pair=pair9.apply(rank,rows,data,old)
    changes={k:pair[k] for k in rows if pair[k]!=old[k]}
    subs={k:rows[k] for k in changes}
    result=dict(old)
    result.update(segments.apply(v7[1],subs,changes))
    if cfg['service']:result.update(service_fix(rows,data,old,v7[1]))
    return old,context(rows,data,grammar(rows,data,result,lease,cfg),cfg)

def context(rows,data,out,cfg):
    if cfg.get('role'):
        import role9
        out=role9.apply(rows,data,out)
    if cfg.get('attributes'):
        import attributes9
        out=attributes9.apply(rows,data,out)
    return check_rows(rows,out)

def state(cfg):
    files=[*ROOT.glob('*.py'),ROOT/'selection9.json']
    if cfg.get('dual',False):files.append(ROOT.parent/'experiments'/'final_large123.npz')
    if cfg['turns']:files.append(ROOT/'turns_final.npz')
    if cfg['service']:files.append(ROOT/'service_final.npz')
    return {**fingerprint(),**{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}

def main(reuse):
    cfg=json.loads((ROOT/'selection9.json').read_text(encoding='utf8'))
    manifest=ROOT/'manifest9.json'
    if not reuse:
        train_base()
        if cfg.get('dual',False):
            from pipeline import run
            tr,va,te=datasets()
            run(tr,{**va,**te},'final',['large'],seed=123,epochs=2)
        if cfg['service']:
            import special9
            special9.run(['final'])
        if cfg['turns']:
            import turns9
            turns9.run()
    verify(MODELS)
    if reuse and json.loads(manifest.read_text(encoding='utf8'))!=state(cfg):
        raise ValueError('Incompatible cache')
    train,val,test=datasets()
    rows=unlabeled({**val,**test})
    data=load(['final'],NAMES+['large42:2'])
    validate(rows,pattern(train),data)
    _,out=infer(rows,data,train_models(train),cfg)
    for filename,part in [('validation.csv',val),('answer.csv',test)]:
        save(ROOT.parent/filename,{k:{'target_price':out[k]} for k in part})
    print('validation',metric(val,out))
    if not reuse:manifest.write_text(json.dumps(state(cfg)),encoding='utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--reuse',action='store_true')
    main(parser.parse_args().reuse)
