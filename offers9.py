"""Hypotheses on service budgets and competing providers. No ID or amount lookup."""
import re,json
import numpy as np
from collections import defaultdict
from solve import pattern
from scipy.special import expit,logit
from boundary import refine
from intent import adjust
from guard import check_rows
import segments
from dialog9 import _align,TAG,ESC,UNIT

COST=re.compile(r'(?:(?:в\s+)?райо?не|примерно|около|рас+читыва\w*|думал[аи]?|ориентир\w*|предполагал[аи]?|надеял\w*|уложи\w*|ожидал[аи]?|планировал[аи]?)\b[^\d.!?]{0,20}@|@.{0,15}уложи')
ALT=re.compile(r'\b(?:наш[её]л|нашл[аи]|предложили|предлагают|предлагали|договорил\w*|готовы\s+(?:сделать|выполнить))\b[^\d.!?]{0,22}@|@[^\d.!?]{0,18}\b(?:предложили|предлагают|предлагали|наш[её]л|нашл[аи]|сделают|согласны)\b')
UNIT_EXTRA=re.compile(r'@\s*(?:человек|км|шт|час\w*|мин\w*|год\w*|кг|дней|соток|смен\w*|процент\w*|метр\w*|этаж\w*|кв\w*)\b|@\s*[%:/х×]|[х×:]\s*@')
PAID=re.compile(r'\b(?:купил\w*|заплатил\w*|отдал\w*|обошл\w*|платил\w*|прошл\w*)\b')
SELL=re.compile(r'(?:продам|отдам|сдам|сделаю|готова? (?:сделать|выполнить)|предоставлю|выполню|работаю)\s+(?:вам\s+)?за\s*@')
CUES=('competitor','estimate','offers','offers-strong','roles','cautious')
def classify(rows,data):
    keys,raw,values,_=data
    flags=np.zeros((len(keys),3),dtype=bool)
    by=defaultdict(list)
    for i,k in enumerate(keys):by[k].append(i)
    for k,idx in by.items():
        turns=[(bool(m['side']),TAG.sub(lambda m:' '*len(m[0]),m['text'] or '')) for m in json.loads(rows[k]['payload'])]
        for i,j,a,b in _align(turns,idx,raw):
            t=ESC.sub('      ',turns[j][1]).lower().replace('ё','е')
            s=' '.join((t[:a][-65:]+'@'+t[b:][:60]).split())
            if UNIT_EXTRA.search(s) or PAID.search(s) or values[i]<=0:continue
            if values[i]<30 and not re.search(r'[ркт₽]',raw[i].lower()) and not re.search(r'@\s*(?:тыс|т\.?р|₽|руб)',s):continue
            flags[i]=[bool(ALT.search(s)),bool(COST.search(s)),bool(SELL.search(s))]
    return flags

def apply(rows,data,control,edge,names):
    keys,raw,vals,p=data
    flag=classify(rows,data)
    delta=adjust(rows,data)
    out={}
    for name in names:
        y=dict(control)
        picks={}
        for i in np.flatnonzero(flag.any(axis=1)):
            k=keys[i]
            alt,budget,provider=flag[i]
            if provider:
                if name in ('roles','cautious') and y[k]==raw[i]:
                    y[k]='NONE'
                continue
            if name=='roles' or control[k]!='NONE':continue
            if not ((alt and name!='estimate') or (budget and name!='competitor')):continue
            score=float(p[i].mean())
            if score<(.20 if name in ('offers-strong','cautious') else .12):continue
            if np.max(p[i])<.32 or (p[i]>.10).sum()<2:continue
            bonus=.95 if alt else 1.05
            score=expit(logit(score)+max(delta[i],0)+bonus)
            if score>=.35 and score>picks.get(k,(0,None))[0]:picks[k]=(score,str(raw[i]))
        sub={k:rows[k] for k in picks}
        y.update(segments.apply(edge,sub,refine(sub,{k:t[1] for k,t in picks.items()})))
        out[name]=check_rows(rows,y)
    return out
