import numpy as np
from selection import choose, datasets, load, metric, paired
from boundary import refine
from intent import adjust
from negotiation import revise
from config import THRESHOLDS
from evaluate import paired
from guard import check_rows


def predict(rows,data,mix,thresholds=THRESHOLDS):
    keys,raw,v,prob=data
    confidence = prob @ mix
    p=np.clip(confidence,1e-6,1-1e-6)
    p=1/(1+np.exp(-np.log(p/(1-p))-adjust(rows,data)))
    selected = choose(rows, (keys, raw, v, p[:, None]), [1], thresholds)
    result = revise(rows, (keys, raw, v, confidence), refine(rows, selected))
    return check_rows(rows, result)


if __name__=='__main__':
    import sys
    train,val,test=datasets()
    names=['lr42','cat42']+sys.argv[1:]
    data=load(['final'],names)
    prior=np.array([.5,.5]+[0.]*(len(names)-2))
    base=predict(val,data,prior)
    print('control+',metric(val,base))
    for j in range(2,len(names)):
        one=np.eye(len(names))[j]
        pred=predict(val,data,(prior+one)*.5)
        print(names[j],metric(val,predict(val,data,one)), 'blend',metric(val,pred),'P',round(paired(val,base,pred)[1],3))
    if len(names)>3:
        mix=prior*.5
        mix[2:]=.5/(len(names)-2)
        print('combined',mix,metric(val,predict(val,data,mix)))
