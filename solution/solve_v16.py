"""Isolated inference after solve_v10, preprocess18 and the two E5 fits."""
from preprocess18 import ROOT,combine,np,hashlib,defaultdict,datasets,unlabeled
from solve import save
from score import read_csv
from guard import check_rows
from selection import metric
from config import WEIGHTS,THRESHOLDS
from blend import predict
def second(result,src,n):
    with np.load(ROOT/result,allow_pickle=False) as z:
        assert z['digest'].item()==hashlib.sha256((ROOT/src).read_bytes()).hexdigest()
        p=z['p']
    assert p.shape==(2,n) and np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    return p[1]
def choose(base,full,idx,cats,folds,mean,focus):
    key,raw,amount,models=[u[idx] for u in full]
    score=(models.astype(float).mean(1)+np.where(cats=='Realty',focus.astype(float),(mean.astype(float)+focus.astype(float))/2))/2
    groups=defaultdict(list)
    for i in np.flatnonzero((folds==5)&(cats!="Realty")):
        if cats[i]!='Services':groups[key[i]].append(i)
    out=base.copy()
    for k,j in groups.items():
        old=base[k]
        if old!='NONE' and old not in raw[j]:continue
        best=max(j,key=lambda i:(score[i],raw[i]==old,amount[i]))
        proposed=str(raw[best]) if score[best]>=.45 else 'NONE'
        if cats[best]=='Realty' or old=='NONE' or proposed=='NONE':out[k]=proposed
    return out
def apply(folder,output):
    idx,_,_,cats,folds,_,full=combine()
    _,va,te=datasets()
    files=[('validation.csv',va),('answer.csv',te)]
    base={}
    for name,g in files:
        rows=read_csv(folder/name,['chat_id','target_price'])
        base.update(check_rows(unlabeled(g),{k:r['target_price'] for k,r in rows.items()}))
    # Regenerate v5 predictions from the same final model probabilities.
    from selection import load
    from solve_v7 import NAMES
    data=load(['final'],NAMES+['large42:2'])
    rows=unlabeled({**va,**te})
    v5=predict(rows,data,WEIGHTS,THRESHOLDS)
    base={k:(v5[k] if r['vertical']=='Services' else base[k]) for k,r in rows.items()}
    mean=second('e5result.npz','e5pack.npz',len(idx))
    focus=second('focus15.npz','chron15.npz',len(idx))
    out=check_rows(unlabeled({**va,**te}),choose(base,full,idx,cats,folds,mean,focus))
    for name,g in files:save(output/name,{k:{'target_price':out[k]} for k in g})
    print('validation',metric(va,out))
    return out
if __name__=='__main__':apply(ROOT.parent,ROOT.parent)
