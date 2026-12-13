"""Reproduce the v10 per-category configuration in an isolated folder."""
from solve_v9 import ROOT,train_base,validate,unlabeled,NAMES,train_models,fingerprint
from pipeline import datasets
from selection import load,metric
from solve import pattern,save
from config import MODELS
from guard import verify
from deployment10 import infer10
import argparse,hashlib,json

def state(cfg):
    files=[*ROOT.glob('*.py'),ROOT/'selection10.json']
    if cfg.get('dual',False):files.append(ROOT.parent/'experiments'/'final_large123.npz')
    if cfg['turns']:files.append(ROOT/'turns_final.npz')
    if cfg['service']:files.append(ROOT/'service_final.npz')
    return {**fingerprint(),**{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}

def main(reuse):
    cfg=json.loads((ROOT/'selection10.json').read_text(encoding='utf8'))
    manifest=ROOT/'manifest10.json'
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
    out=infer10(rows,data,train_models(train),cfg)
    for filename,part in [('validation.csv',val),('answer.csv',test)]:
        save(ROOT.parent/filename,{k:{'target_price':out[k]} for k in part})
    print('validation',metric(val,out))
    if not reuse:manifest.write_text(json.dumps(state(cfg)),encoding='utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--reuse',action='store_true')
    main(parser.parse_args().reuse)
