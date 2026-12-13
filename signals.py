import re

_NUM = re.compile(r'(?<!\d)\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?')
_MONEY = r'(?:руб\w*|р\.?|₽|тыс\w*|[кk]|т\.?р\.?)'
_INTENT = r'забер|возьм|куплю|беру|готов|предлож|даю|дам\b|отдад|уступ|продад|соглас|рассмотр'
_TRADE = r'обмен|меняю|поменя|доплат|бартер|трейд'
_DELIVERY = r'достав|отправ|пересыл|курьер|самовывоз|сдэк|почт|авито\s*д'
_DISCOUNT = r'торг|скид|скин|уступ|сброс|дешев|подвин|миним|крайн|последн\w* цен'
_UNIT = r'(?:шт\w*|кг|гр|г|мг|см|мм|км|м[²³23]?|литр\w*|л|час\w*|ч|мин\w*|дн\w*|день|сут\w*|мес\w*|лет|год\w*|раз\w*|чел\w*|мест\w*|комн\w*|этаж\w*|сот\w*|пар\w*|упак\w*|тонн\w*|%)(?!\w)'
_TECH = r'(?:гб|gb|тб|tb|мб|mb|гц|hz|мгц|ghz|вт|квт|w|вольт\w*|в|ампер\w*|мач|mah|лс|л\.с\.|дюйм\w*|дж|mp|мп|об/мин)(?!\w)'
_SERVICE = r'услуг|работ|ремонт|установ|монтаж|аренд|заказ|занят|сеанс|смен|выезд|оплат'
_BUDGET = r'бюджет|располагаю|на руках|есть только|только есть|максимум|потолок|не больше|не более|уложиться'
_ACCEPT = r'соглас|хорошо|ладно|давайте|забирай|приезжа|договорил|устраива|подойдет|\bда\b|\bок(?:ей)?\b'
_REJECT = r'\bнет\b|мало|низк|дешев|не отдам|не готов|не интерес|не подходит|откаж|без торга|не прода|не соглас'

def _norm(s):
    return (s or '').lower().replace('ё', 'е').replace('\xa0', ' ').replace('\u202f', ' ')

def _has(pattern, s):
    return bool(re.search(pattern, s))

def _value(s):
    m = _NUM.search(s)
    if not m:
        return 0.0
    v = float(m.group().replace(' ', '').replace(',', '.'))
    return v * (1000 if _has(r'^\s*(?:тыс|[кk]\b|т\.?\s*р\b)', s[m.end():]) else 1)

def _values(s):
    return [_value(s[m.start():m.end()+10]) for m in _NUM.finditer(s)]

def signals(messages, i, start, end, vertical):
    def txt(j):
        return _norm(messages[j].get('text', ''))
    n = len(messages)
    a = b = i
    while a and not messages[a-1].get('side'):
        a -= 1
    while b+1 < n and not messages[b+1].get('side'):
        b += 1
    raw = messages[i].get('text') or ''
    left, span, right = map(_norm, (raw[:start], raw[start:end], raw[end:]))
    s = left + span + right
    pre = ' '.join(txt(j) for j in range(a, i))
    post = ' '.join(txt(j) for j in range(i+1, b+1))
    prev = txt(a-1) if a else ''
    reply = txt(b+1) if b+1 < n else ''
    near = left[-45:] + span + right[:45]
    block = ' '.join((pre, s, post))
    v = _value(span + ('' if _NUM.search(span) is None else ' ' + right[:10].lstrip()))
    if _NUM.search(span):
        v = _value(span + re.match(r'\s*[а-яa-z₽.]*', right).group())
    before = [x for j in range(i) if not messages[j].get('side') for x in _values(txt(j))]
    rv, pv = _values(reply), _values(prev)
    tail = right.lstrip()
    f = dict(value=v, digits=sum(c.isdigit() for c in span), length=len(s),
             position=start/max(1, len(raw)), first=i == 0, index=i,
             same_before=i-a, same_after=b-i, has_reply=bool(reply),
             numbers=len(_values(s)), round100=v > 0 and v % 100 == 0,
             standalone=not left.strip() and not right.strip(' .!?₽'),
             question='?' in s, money=_has(r'^\s*'+_MONEY+r'(?!\w)', right) or _has(_MONEY+r'$', span),
             unit=_has('^'+_UNIT, tail), technical=_has('^'+_TECH, tail),
             year=1900 <= v <= 2035, phone=10 <= sum(c.isdigit() for c in span) <= 12,
             model=_has(r'[a-zа-я]\s*$', left) and _has(r'[a-zа-я]$', left),
             dimension=_has(r'\d\s*[xх×*/:]\s*$', left) or _has(r'^\s*[xх×*/:]\s*\d', right),
             range_left=_has(r'\d\s*(?:[-–—]|до)\s*$', left),
             range_right=_has(r'^\s*(?:[-–—]|до)\s*\d', right),
             limit=_has(r'\b(?:до|от|за|по|около|максимум)\s*$', left),
             for_price=_has(r'\bза\s*$', left), per_unit=_has(r'^\s*(?:руб\w*|₽|р\.?)?\s*(?:за\b|/)', right),
             repeated=v > 0 and v in before, repeat_count=before.count(v) if v else 0,
             adjacent_repeat=v > 0 and v in _values(pre+' '+post),
             seller_echo=v > 0 and v in rv, previous_price=v > 0 and v in pv,
             reply_number=bool(rv), reply_accept=_has(_ACCEPT, reply), reply_reject=_has(_REJECT, reply),
             reply_higher=any(x > v for x in rv), reply_lower=any(0 < x < v for x in rv),
             seller_discount=_has(_DISCOUNT, prev), service_vertical=_has(r'услуг|service|работ', _norm(vertical)))
    for name, pattern in [('intent', _INTENT), ('exchange', _TRADE), ('delivery', _DELIVERY),
                          ('discount', _DISCOUNT), ('budget', _BUDGET), ('service', _SERVICE)]:
        f[name] = _has(pattern, near)
        f[name+'_block'] = _has(pattern, block)
        f[name+'_reply'] = _has(pattern, reply)
    return f