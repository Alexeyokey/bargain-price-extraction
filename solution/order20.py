from preprocess18 import *
from preprocess18 import LABELS as NAMES
from solve import NUM
from collections import Counter
import unicodedata
STATS=Counter()
RX=re.compile(PRICE,re.I)
def scrub(s):
    s=re.sub(r'\S*[@:/]\S*\.\S*|\S*@\S*',' ',s).replace('>',' ').replace('<',' ')
    return ' '.join(s.split())
def tokens_for(price):
    v=amount(price)
    if not math.isfinite(v):return 0.
    return v
def relative(value,anchor):
    if value==anchor:return 'равно'
    return 'ниже' if value<anchor else 'выше'
def mark(raw,anchor):
    size=len(re.sub(r'\D','',raw))
    unit=re.sub(r'[^а-яА-ЯёЁa-zA-Z₽.]','',raw).strip('.')
    suffix=(' '+unit) if unit else ''
    x=tokens_for(raw)
    if not x:return 'ноль'+suffix
    return 'N'*min(size,7)+suffix+' ('+relative(x,anchor)+')'
def one(ms,t,hit,cat):
    j,a,b,r=hit
    assert t[j][a:b]==r and not ms[j]['side']
    x=tokens_for(r)

    role=lambda i:'Продавец' if ms[i]['side'] else 'Покупатель'
    def convert(s):
        return RX.sub(lambda m:mark(m[0],x),scrub(s))
    def render(i):
        return role(i)+': '+convert(t[i])
    prev=' | '.join(render(i) for i in range(max(j-4,0),j) if t[i].strip())[-220:]
    nxt=' | '.join(render(i) for i in range(j+1,min(len(ms),j+5)) if t[i].strip())[:225]
    before=' | '.join(w for w in (NAMES[cat],prev,'Покупатель: '+convert(t[j][:a])[-120:]) if w)
    middle=re.sub(r'\d+',lambda m:'N'*min(len(m[0]),7),scrub(r))
    s=before+' >>> '+middle+' <<< '+convert(t[j][b:])[:120]+' | '+nxt
    start=len(before)+5
    assert s[start:start+len(middle)]==middle and middle and not re.search(r'[@\d]',s)
    return s,start,start+len(middle)
def collect():
    tr,va,te=datasets()
    va,te=unlabeled(va),unlabeled(te)
    idx,_,_,cats,folds,y,full=combine()
    by=defaultdict(list)
    for i,k in enumerate(full[0]):by[k].append(i)
    order={i:j for j,i in enumerate(idx)}
    seq=['']*len(idx)
    for f,(aa,bb) in enumerate([*splits(tr),(tr,{**va,**te})]):
        for k,r,ms,ids,hits in exact(bb,pattern(aa),by,full):
            t=clean_messages(ms)
            for i,h in zip(ids,hits):
                if i not in order:continue
                l=order[i]
                assert folds[l]==f and cats[l]==r['vertical'] and not seq[l]
                seq[l]=one(ms,t,h,cats[l])
    assert all(seq)
    return seq,cats,folds,y
def run():
    seq,cats,folds,y=collect()
    tok=Tokenizer.from_file(str(ROOT/'e5/tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    chunks=tok.encode_batch([e[0] for e in seq])
    ids=[];lens=[];pos=[];ends=[]
    for (s,start,end),r in zip(seq,chunks):
        anchor=r.char_to_token(start)
        tail=r.char_to_token(end-1)
        assert anchor is not None and tail is not None and anchor<=tail
        a=max(1,min(len(r.ids)-191,anchor-92))
        clip=[0]+r.ids[a:a+190]+([2] if a+190<len(r.ids) else [])
        assert 1 not in clip and clip[0]==0 and clip[-1]==2 and 0<anchor-a+1<=tail-a+1<len(clip)-1
        pos.append(anchor-a+1)
        ends.append(tail-a+2)
        ids.extend(clip)
        lens.append(len(clip))
    path=ROOT/'order20.npz'
    np.savez_compressed(path,tokens=np.array(ids,np.int32),lens=np.array(lens,np.int32),
        pos=np.array(pos,np.int32),ends=np.array(ends,np.int32),folds=folds,y=y,cats=np.array([list(NAMES).index(c) for c in cats],np.int8))
    print(STATS)
    print(len(lens),len(ids),min(lens),max(lens),sum(l==192 for l in lens),hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=='__main__':run()
