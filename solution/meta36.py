"""Cross-fitted calibration for candidate amounts in the three product categories."""
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

LIMITS={'Goods':(.65,.20),'Transport':(.52,.29),'Realty':(.65,.20)}
def decide(rows,base,family,keys,raw,fold,training_reference,limits=LIMITS):
    groups=defaultdict(dict)
    pool=.75*family.mean(axis=1)+.25*np.median(family,axis=1)
    for i,k in enumerate(keys):
        if rows[k]['vertical'] not in limits:continue
        word=str(raw[i])
        if word in groups[k] and pool[i]<=pool[groups[k][word]]:continue
        groups[k][word]=i
    out=dict(base)
    stats={}
    for cat,(high,low) in limits.items():
        X=[]; y=[]; folds=[]; selected=[]
        for k,options in groups.items():
            if rows[k]['vertical']!=cat:continue
            def record(old):
                if old!='NONE' and old not in options:return None
                choice=old if old!='NONE' else max(options,key=lambda w:pool[options[w]])
                i=options[choice]
                other=max([pool[j] for j in options.values() if j!=i]+[0.])
                p=family[i]; f=fold[i]
                q=np.clip(p,.01,.99)
                return choice,int(f),[*np.log(q/(1-q)),pool[i],pool[i]-other,np.ptp(p),np.median(p),float(len(options)>1),np.log(len(options))]
            f=int(fold[next(iter(options.values()))])
            if f<5:
                ref=record(training_reference[k])
                if ref is not None:
                    X.append(ref[2]);folds.append(f);y.append(int(rows[k]['target']==ref[0]))
            r=record(base[k])
            if r is not None:selected.append((k,*r))
        X=np.array(X);folds=np.array(folds);y=np.array(y)
        stats[cat]={}
        with threadpool_limits(limits=1):
            for f in range(6):
                sub=folds!=f
                clf=LogisticRegression(C=.1,max_iter=500).fit(X[sub],y[sub])
                assert clf.n_iter_[0]<500
                dest=[item for item in selected if item[2]==f]
                post=clf.predict_proba([item[3] for item in dest])[:,1]
                for (k,word,_,_),p in zip(dest,post):
                    if base[k]=='NONE' and p>=high:out[k]=word
                    elif base[k]!='NONE' and p<=low:out[k]='NONE'
                stats[cat][f]=[len(dest),int(sub.sum())]
    return out,stats
