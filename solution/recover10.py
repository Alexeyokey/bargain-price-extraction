"""Positive corrections only. Every restoration must survive the existing vetoes."""
from config import THRESHOLDS
from selection import choose
from guard import check_rows
from solve_v7 import subset
import numpy as np
from scipy.special import expit,logit
from intent import adjust
from negotiation import revise
from boundary import refine
import segments,attributes9

def restore(rows,d,control,edge,method,offset=0.,aux=None):
    if any('target' in r for r in rows.values()):raise ValueError('labels in inference')
    if not rows:return {}
    basic=d[3].mean(axis=1)
    if method=='trees':
        confidence=.5*basic+.5*d[3][:,1:3].mean(axis=1)
    elif method=='neural':
        confidence=.5*basic+.5*d[3][:,3]
    elif method=='prior':
        confidence=basic
    elif method=='aux':
        if aux is None or aux.shape!=basic.shape:raise ValueError('incorrect auxiliary model')
        confidence=.5*basic+.5*aux
    else:raise ValueError(method)
    p=expit(logit(np.clip(confidence,1e-6,1-1e-6))+adjust(rows,d))
    cut={k:v+offset for k,v in THRESHOLDS.items()}
    y=choose(rows,(*d[:3],p[:,None]),[1],cut)
    raw={k:v for k,v in y.items() if control[k]=='NONE' and v!='NONE'}
    part={k:rows[k] for k in raw}
    block=subset((*d[:3],confidence),part)
    labels=revise(part,block,refine(part,raw))
    labels=segments.apply(edge,part,labels)
    labels=attributes9.apply(part,block,labels)
    return check_rows(rows,{**control,**labels})

def run(rows,d,control,edge,recipe):
    out=dict(control)
    for v,(method,offset) in recipe.items():
        small={k:r for k,r in rows.items() if r['vertical']==v and control[k]=='NONE'}
        out.update(restore(small,subset(d,small),{k:'NONE' for k in small},edge,method,offset))
    return check_rows(rows,out)
