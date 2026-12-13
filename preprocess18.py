"""Local preparation of token IDs for the two E5 classifiers."""
from pathlib import Path
from pipeline import datasets,splits
from selection import load
from solve_v7 import NAMES,unlabeled
from solve import pattern,PRICE
from amounts import amount
from prompt11 import _clean
from tokenizers import Tokenizer
from collections import defaultdict, Counter
import os,json,hashlib,math,re,numpy as np
ROOT=Path(__file__).resolve().parent
TAG=re.compile(r"<[^>]*>")
ESC=re.compile(r"\\u[0-9a-fA-F]{4}")
def exact(group,rx,by,full):
    for k,r in group.items():
        msgs=json.loads(r['payload'])
        hits=[]
        for j,m in enumerate(msgs):
            if m['side']:continue
            t=TAG.sub(lambda m:'#'*len(m[0]),m['text'] or '')
            for hit in rx.finditer(t):
                hits.append((j,*hit.span(),hit.group()))
        ids=by[k]
        assert [x[3] for x in hits]==list(full[1][ids])
        yield k,r,msgs,ids,hits

NONPRICE=re.compile(r'(?i)час|минут|мес|дн[яе]|феврал|апрел|марта|ноябр|декабр|понедел|запис|август|суббот|воскрес|вторник|среду|четверг|пятниц')
def clean_messages(msgs):
    return [_clean(m.get('text') or '') for m in msgs]
def compatible(t,a,b,raw):
    return t[a:b]==raw and not re.search(r'[<>@]',raw) and len(raw)<=32
def abstract(t):
    t=re.sub(r'\S*[@:/]\S*\.\S*|\S*@\S*',' ',t)
    t=re.sub(r'\d+',lambda m: 'N'*min(len(m[0]),6),t)
    return ' '.join(t.split())
def context(msgs,clean,hit):
    j,a,b,raw=hit
    assert not msgs[j]['side'] and (msgs[j]['text'] or '')[a:b]==raw
    if not compatible(clean[j],a,b,raw):return
    if any(m.start()<b and m.end()>a for m in ESC.finditer(msgs[j]['text'] or '')):return
    pivot=abstract(raw)
    if not pivot or not re.search(r'\d',raw):return
    def role(i):
        return 'Продавец' if msgs[i]['side'] else 'Клиент'
    def render(i):
        return role(i)+': '+abstract(clean[i])
    prev=' '.join(render(i) for i in range(max(j-4,0),j) if clean[i].strip())[-210:]
    nxt=' '.join(render(i) for i in range(j+1,min(j+5,len(msgs))) if clean[i].strip())[:190]
    curr=abstract(clean[j][:a])[-100:]+' >>> '+pivot+' <<< '+abstract(clean[j][b:])[:100]
    prior=[amount(m[0]) for i in range(max(0,j-6),j) if msgs[i]['side'] for m in re.finditer(PRICE,clean[i],re.I)]
    prior=[x for x in prior if x>0]
    x=amount(raw)
    tag='год' if re.fullmatch(r'(19|20)\d\d',raw) else ''
    if prior and x>0:
        if x in prior:tag+=' совпадает с числом продавца'
        elif x<prior[-1]:tag+=' меньше числа продавца'
        else:tag+=' больше числа продавца'
    if NONPRICE.search(prev+curr+nxt):tag+=' время'
    result=' '.join(f'Клиент: {curr}. {tag}. До: {prev}. После: {nxt}'.split())
    if re.search(r'[@\d]',result):raise ValueError('input redaction')
    return result

LABELS={'Services':'Услуги','Goods':'Товар','Realty':'Недвижимость','Transport':'Транспорт'}
def redact(s):
    s=re.sub(r'\S*[@:/]\S*\.\S*|\S*@\S*',' ',s)
    s=re.sub(r'\d+',lambda m:'N'*min(6,len(m[0])),s)
    return ' '.join(s.split())
def ranked(t):
    # Synthetic prices by digit width and order. Identical units keep identical relative values.
    table=defaultdict(set)
    for s in t:
        for m in re.finditer(r'\d+',s):
            if len(m[0])<9:table[len(m[0])].add(m[0])
    rank={}
    for length,vals in table.items():
        for i,v in enumerate(sorted(vals)):
            z=math.floor(1+8*(i+1)/(len(vals)+1))
            rank[v]=str(z)+'0'*(length-1)
    def replace(m):
        return rank.get(m[0],'N')
    def anonymize(s):
        s=re.sub(r'\S*[@:/]\S*\.\S*|\S*@\S*',' ',s)
        assert not re.search('@',s)
        return ' '.join(re.sub(r'\d+',replace,s).split())
    return anonymize
def one(ms,t,hit,cat):
    j,a,b,r=hit
    assert t[j][a:b]==r and not ms[j]['side']
    safe=ranked(t[max(j-5,0):j+6])
    role=lambda i:'Продавец' if ms[i]['side'] else 'Покупатель'
    line=lambda i:role(i)+': '+safe(t[i])
    prev=' | '.join(line(i) for i in range(max(j-4,0),j) if t[i].strip())[-195:]
    nxt=' | '.join(line(i) for i in range(j+1,min(len(ms),j+5)) if t[i].strip())[:195]
    # Preserve full word and punctuation context while keeping the anchor near the middle.
    focus=safe(t[j][:a])[-115:]+' >>> '+safe(r)+' <<< '+safe(t[j][b:])[:115]
    s=' | '.join(w for w in (LABELS[cat],prev,'Покупатель: '+focus,nxt) if w)
    return s

def combine():
    tr,va,te=datasets()
    a=load(range(5),NAMES+['nn42:2'])
    b=load(['final'],NAMES+['large42:2'])
    full=tuple(np.concatenate([u,v]) for u,v in zip(a,b))
    by=defaultdict(list)
    for i,k in enumerate(full[0]):by[k].append(i)
    pairs={}
    for f,(aa,bb) in enumerate([*splits(tr),(tr,unlabeled({**va,**te}))]):
        for k,r,ms,ids,hits in exact(bb,pattern(aa),by,full):
            cleaned=clean_messages(ms)
            for i,h in zip(ids,hits):
                first=context(ms,cleaned,h)
                if first is None:continue
                cat=r['vertical']
                pairs[i]=(first,one(ms,cleaned,h,cat),cat,f,int(r['target']==h[-1]) if f<5 else -1)
    idx=np.array(sorted(pairs),np.int64)
    txt,seq,cats,folds,y=map(np.asarray,zip(*(pairs[i] for i in idx)))
    folds=folds.astype(np.int8)
    y=y.astype(np.int8)
    assert np.array_equal(folds==5,y<0)
    return idx,txt,seq,cats,folds,y,full
def mean_pack(txt,cats,folds,y):
    root=ROOT
    t=Tokenizer.from_file(str(root/'e5/tokenizer.json'))
    t.no_padding()
    t.enable_truncation(max_length=192)
    names={'Services':'Услуги','Goods':'Товар','Realty':'Недвижимость','Transport':'Транспорт'}
    seq=['query: '+names[c]+' | '+s.replace('>>>','[цена:').replace('<<<',']') for c,s in zip(cats,txt)]
    parts=t.encode_batch(seq)
    lens=np.array([len(r.ids) for r in parts],np.int32)
    assert all(r.ids[0]==0 and r.ids[-1]==2 and 1 not in r.ids for r in parts)
    tokens=np.concatenate([np.asarray(r.ids,dtype=np.int32) for r in parts])
    path=root/'e5pack.npz'
    np.savez_compressed(path,tokens=tokens,lens=lens,folds=folds,y=y,cats=np.array([list(names).index(c) for c in cats],np.int8))
    print(len(parts),len(tokens),lens.min(),lens.max(),int((lens==192).sum()),hashlib.sha256(path.read_bytes()).hexdigest())

def focus_pack(seq,cats,folds,y):
    tok=Tokenizer.from_file(str(ROOT/'e5/tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    chunks=tok.encode_batch(list(seq))
    ids=[];lens=[];pos=[]
    for s,r in zip(seq,chunks):
        start=s.find('>>> ')
        anchor=r.char_to_token(start+4)
        assert anchor is not None
        a=max(1,min(len(r.ids)-191,anchor-92))
        clip=[0]+r.ids[a:a+190]+([2] if a+190<len(r.ids) else [])
        assert 1 not in clip and clip[0]==0 and clip[-1]==2 and 0<anchor-a+1<len(clip)-1
        pos.append(anchor-a+1)
        ids.extend(clip)
        lens.append(len(clip))
    path=ROOT/'chron15.npz'
    np.savez_compressed(path,tokens=np.array(ids,np.int32),lens=np.array(lens,np.int32),
        pos=np.array(pos,np.int32),folds=folds,y=y,cats=np.array([list(LABELS).index(c) for c in cats],np.int8))
    print(len(lens),len(ids),min(lens),max(lens),sum(l==192 for l in lens),hashlib.sha256(path.read_bytes()).hexdigest())

def prepare():
    idx,txt,seq,cats,folds,y,full=combine()
    mean_pack(txt,cats,folds,y)
    focus_pack(seq,cats,folds,y)
if __name__=='__main__':prepare()
