"""Train the baseline and add the Services intent model, in an isolated solution folder."""
import argparse
from pathlib import Path
from deployment11 import infer11
from selection import load,metric
from solve_v7 import NAMES,unlabeled
from pipeline import datasets
from score import read_csv
from solve import DATA,save

def apply(folder,output):
    tr,va,te=datasets()
    rows=unlabeled({**va,**te})
    d=load(range(5),NAMES+['nn42:2'])
    x=load(['final'],NAMES+['large42:2'])
    files=[('validation.csv',va),('answer.csv',te)]
    base={}
    for name,part in files:
        raw=read_csv(folder/name,['chat_id','target_price'])
        if list(raw)!=list(part):raise ValueError('baseline ID alignment')
        base.update({k:v['target_price'] for k,v in raw.items()})
    pred=infer11(tr,rows,d,x,base)
    for name,part in files:
        save(output/name,{k:{'target_price':pred[k]} for k in part})
        print(name,len(part),'changes',sum(base[k]!=pred[k] for k in part))
    print('validation',metric(va,pred))
    return pred

if __name__=='__main__':
    import solve_v10
    if Path(__file__).resolve().parent!=solve_v10.ROOT:
        raise RuntimeError('Run from the standalone archive only')
    parser=argparse.ArgumentParser()
    parser.add_argument('--reuse',action='store_true')
    solve_v10.main(parser.parse_args().reuse)
    apply(DATA,DATA)
