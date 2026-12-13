from collections import defaultdict
import numpy as np
from pipeline import CACHE, datasets, splits
from evaluate import report, paired


def load(folds, models):
    arrays = []
    for fold in folds:
        scores = []
        for model in models:
            filename, _, epoch = model.partition(':')
            with np.load(CACHE/f'{fold}_{filename}.npz') as data:
                indices = (data['keys'], data['raw'], data['values'])
                if scores:
                    if not all(np.array_equal(a,b) for a,b in zip(ids, indices)):
                        raise ValueError(f'Candidate order mismatch for {model} in {fold}')
                ids = indices
                probs = data['proba']
                scores.append(probs[int(epoch)-1] if epoch else probs)
        arrays.append((*ids, np.column_stack(scores)))
    return tuple(np.concatenate(x) for x in zip(*arrays))


def choose(rows, data, weights, thresholds, margin=0.):
    keys,raw,values,probs = data
    groups = defaultdict(list)
    for k,s,v,p in zip(keys,raw,values,probs@weights):
        if k in rows and p >= thresholds.get(rows[k]['vertical'],.4):
            groups[k].append((p,v,str(s)))
    out = dict.fromkeys(rows,'NONE')
    for k,options in groups.items():
        best = max(options,key=lambda x:x[0])
        if margin:
            best = max((x for x in options if x[0]>=best[0]-margin),key=lambda x:(x[1],x[0]))
        out[k] = best[2]
    return out


def metric(gold,pred):
    counts = defaultdict(lambda:[0,0])
    for k,r in gold.items():
        g,p = r['target'],pred[k]
        totals = counts[r['vertical']]
        totals[0] += 2*(g==p and g!='NONE')
        totals[1] += int(g!='NONE') + int(p!='NONE')
    result = [a/max(b,1) for _,(a,b) in sorted(counts.items())]
    return np.round(result+[np.mean(result)],5)


if __name__ == '__main__':
    import sys
    train, val, test = datasets()
    partitions = {str(i):b for i,(_,b) in enumerate(splits(train))}
    partitions['final'] = val
    for name in sys.argv[1:]:
        data = np.load(CACHE/f'{name}.npz')
        fold = name.split('_')[0]
        gold = partitions[fold]
        for j,p in enumerate(np.atleast_2d(data['proba'])):
            pred = choose(gold,(data['keys'],data['raw'],data['values'],p[:,None]),[1],{})
            print(name,j+1,metric(gold,pred))
