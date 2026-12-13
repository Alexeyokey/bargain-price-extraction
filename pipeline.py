"""Reproducible group splits and independent candidate classifiers."""
import json
import re
import time
from array import array
from solve import DATA, FIELDS, training_rows, read_csv, pattern, examples

CACHE = DATA / 'experiments'
CACHE.mkdir(exist_ok=True)


def datasets():
    val = read_csv(DATA/'val.csv', FIELDS+['target'])
    held = {r['payload'] for r in val.values()}
    train = {k:r for k,r in training_rows().items() if r['payload'] not in held}
    test = read_csv(DATA/'test.csv', FIELDS)
    if train.keys() & val.keys() or train.keys() & test.keys() or val.keys() & test.keys():
        raise ValueError("Overlapping chat IDs across datasets")
    return train, val, test


def splits(train):
    from sklearn.model_selection import StratifiedGroupKFold
    keys = list(train)
    y = [r['vertical']+str(r['target']!='NONE') for r in train.values()]
    ids = {p:i for i,p in enumerate(sorted({r['payload'] for r in train.values()}))}
    groups = [ids[r['payload']] for r in train.values()]
    for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=42).split(keys,y,groups):
        yield tuple({keys[i]:train[keys[i]] for i in idx} for idx in (a,b))


def logistic(a,b,y,extra):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from scipy.sparse import hstack
    blocks = [[],[]]
    for i,weight in [(3,.45),(4,4),(5,1),(6,1.5)] + ([(7,.25),(8,1.5)] if extra else []):
        if i in (3,7):
            vec = DictVectorizer()
            def get(r):
                return r[3] if i==3 else {k:float(v) for k,v in r[7].items() if isinstance(v,bool)}
        else:
            vec = TfidfVectorizer(analyzer='char',ngram_range=(2 if i==4 else 3, 5 if i in (4,6) else 4),
                                  min_df={4:4,5:10,6:8,8:12}[i],sublinear_tf=i==4)
            def get(r):
                return r[i]
        blocks[0].append(vec.fit_transform(map(get,a))*weight)
        blocks[1].append(vec.transform(map(get,b))*weight)
    model = LogisticRegression(C=2,max_iter=400,random_state=42)
    model.fit(hstack(blocks[0],format='csr'),y)
    return model.predict_proba(hstack(blocks[1],format='csr'))[:,1]


def cat(a,b,y):
    import numpy as np
    from catboost import CatBoostClassifier
    def matrix(records):
        if isinstance(records,np.ndarray):
            return records
        return np.asarray([list(r[7].values()) for r in records],dtype=np.float32)
    model = CatBoostClassifier(iterations=800,depth=6,learning_rate=.05,random_seed=42,
                               thread_count=5,allow_writing_files=False,verbose=False)
    model.fit(matrix(a),y)
    return model.predict_proba(matrix(b))[:,1]


class _Expert:
    def __init__(self,cache=False):
        self.cache = {} if cache else None
        self.names = set()

    def matrix(self,rows,regex):
        import numpy as np
        from expert import expert
        buf, meta = array('f'), []
        for key,row in rows.items():
            ms = json.loads(row['payload'])
            hits = []
            for i,m in enumerate(ms):
                if not m['side']:
                    masked = re.sub(r'<[^>]*>',lambda m:'#'*len(m[0]),m['text'] or '')
                    hits.extend((i,m) for m in regex.finditer(masked))
            if not hits:
                continue
            if self.cache is not None:
                # Агрегаты чата зависят от полного набора кандидатов текущего фолда.
                token = key,tuple((i,m.start(),m.end()) for i,m in hits)
                if token in self.cache:
                    block,ids = self.cache[token]
                    buf.extend(block)
                    meta.extend(ids)
                    continue
            start,offset = len(buf),len(meta)
            records = examples({key:row},regex,True)
            for rec,(i,m) in zip(records,hits,strict=True):
                assert key==rec[0] and m[0]==rec[1]
                features = rec[7]
                features.update(expert(ms,i,m.start(),m.end(),row['vertical']))
                if not self.names:
                    self.names.update(features)
                assert features.keys()==self.names
                buf.extend(features.values())
                meta.append(rec[:3])
            if self.cache is not None:
                self.cache[token] = buf[start:],meta[offset:]
        return np.frombuffer(buf,dtype=np.float32).reshape(len(meta),len(self.names)),meta


def run(train,target,name,models,seed=42,epochs=3,batch=16):
    _run(train,target,name,models,seed,epochs,batch,_Expert())


def _run(train,target,name,models,seed,epochs,batch,expert):
    import numpy as np
    start = time.time()
    regex = pattern(train)
    a = b = None
    def labels(records):
        return np.fromiter((train[r[0]]['target']==r[1] for r in records),dtype=np.int64,count=len(records))
    for model in models:
        if model=='expert':
            a = b = None
            x,ids = expert.matrix(train,regex)
            y = labels(ids)
            del ids
            z,out = expert.matrix(target,regex)
            print(name,len(train),len(y),len(out),round(time.time()-start,1),flush=True)
            p = cat(x,z,y)
            del x,z
        else:
            if a is None:
                a = list(examples(train,regex,True))
                b = list(examples(target,regex,True))
                y = labels(a)
                print(name,len(train),len(a),len(b),round(time.time()-start,1),flush=True)
            out = b
            if model in ('nn','large'):
                from neural import fit_predict
                path = DATA/('labse' if model=='large' else 'models')
                p = fit_predict([r[8] for r in a],y,[r[8] for r in b],path,seed,epochs,batch)
            elif model=='marker':
                from marker import fit
                p = fit(a,b,y,DATA/'models',seed=seed,epochs=epochs)
            elif model=='cat':
                p = cat(a,b,y)
            else:
                p = logistic(a,b,y,model=='lr')
        p = np.asarray(p)
        assert np.isfinite(p).all()
        dest = CACHE/f'{name}_{model}{seed}.npz'
        np.savez_compressed(dest,keys=[r[0] for r in out],raw=[r[1] for r in out],
                            values=[r[2] for r in out],proba=p)
        del out,p
        print(dest.name,round(time.time()-start,1),flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--models',nargs='+',choices=['nn','cat','lr','base','expert','large','marker'],required=True)
    parser.add_argument('--folds',nargs='+',default=['0','1','2','3','4'])
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--no-expert-cache',action='store_true')
    args = parser.parse_args()
    train,val,test = datasets()
    folds = set(args.folds)-{'final'}
    expert = _Expert(len(folds)>1 and not args.no_expert_cache)
    if folds:
        for i,(a,b) in enumerate(splits(train)):
            if str(i) in folds:
                _run(a,b,str(i),args.models,args.seed,args.epochs,args.batch,expert)
    del expert
    if 'final' in args.folds:
        run(train,{**val,**test},'final',args.models,args.seed,args.epochs,args.batch)
