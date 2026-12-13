"""Compare decisions out of fold. No validation labels used to fit weights."""
import argparse
from itertools import combinations
import numpy as np
from selection import choose, load, metric
from pipeline import datasets, splits
from tune import tune
from evaluate import paired
from rerank import calibrated


def benchmark(n, models):
    train = datasets()[0]
    parts = [v for _,v in splits(train)][:n]
    gold = {k:r for v in parts for k,r in v.items()}
    keys,raw,values,scores = load(range(n),models)
    if not set(keys).issubset(gold):
        raise ValueError("Incompatible folds")
    print("Goods Realty Services Transport Macro")
    base = None
    for j,m in enumerate(models):
        data = (keys,raw,values,scores[:,j:j+1])
        pred = choose(gold,data,[1],{})
        result = metric(gold,pred)
        if base is None:
            base = pred
        print(m,'fixed',result,'per fold',[round(float(metric(p,pred)[-1]),4) for p in parts])
    for size in range(1,min(3,len(models))+1):
        for cols in combinations(range(len(models)),size):
            if 0 in cols and size>1 and models[0]=='base42':
                continue
            data = (keys,raw,values,scores[:,cols])
            weights, thresholds = tune(gold,*data)
            pred = choose(gold,data,weights,thresholds)
            print('+'.join(models[i] for i in cols),weights,thresholds,metric(gold,pred),flush=True)
            if size==3:
                print('CI vs baseline',paired(gold,base,pred))
                for margin in (.025,.05,.1):
                    print('margin',margin,metric(gold,choose(gold,data,weights,thresholds,margin)))
                # Estimate calibration stability using thresholds learned on the other folds.
                cross = {}
                two_stage = {}
                for part in parts:
                    outside = {k:r for k,r in gold.items() if k not in part}
                    mask = np.fromiter((k in outside for k in keys),dtype=bool)
                    w,t = tune(outside,*(x[mask] for x in data))
                    cross.update(choose(part,data,w,t))
                    two_stage.update(calibrated(outside,tuple(x[mask] for x in data),
                                                part,tuple(x[~mask] for x in data)))
                print('held-out calibration',metric(gold,cross),paired(gold,base,cross))
                print('two-stage',metric(gold,two_stage))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folds',type=int,default=5)
    parser.add_argument('--models',nargs='+',default=['base42','lr42','cat42','nn42:2'])
    args = parser.parse_args()
    benchmark(args.folds,args.models)
