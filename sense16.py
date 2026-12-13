import re
import unittest

_MASK = re.compile(r"<[^>]*>|\\u[0-9a-fA-F]{4}")
_RUB = r"(?:₽|руб(?:л(?:ь|я|ей))?\.?|р\.)"
_SCALE = r"(?:тыс(?:яч(?:а|и|у)?)?\.?|т\.?\s*р\.?|[кk])(?![а-яa-z])"
_NUM = re.compile(
    r"(?<!\d)(\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)([.,]\d+)?"
    rf"(?:\s*({_SCALE}))?(?:\s*{_RUB})?"
)
_KEYS = (
    "client_payment client_order worker_offer wage_request own_item "
    "seller_repeat quote_clarification lower_than_quote explicit_counter "
    "unit_rate subtotal advice seller_accept seller_refuse "
    "confirmed_ellipsis rejected_ellipsis budget materials_included "
    "travel_included materials_extra travel_extra clock_time deadline "
    "dimension duration already_paid previous_deal live_bid "
    "third_party_price negated_bid"
).split()


def _has(pattern, text):
    return re.search(pattern, text) is not None


def _amount(m):
    n = float(re.sub(r"\s", "", m[1]) + (m[2] or "").replace(",", "."))
    return n * (1000 if m[3] else 1)


def _kind(l, x, r):
    money = _has(rf"{_RUB}|{_SCALE}", x) or _has(rf"^\s*{_RUB}", r)
    clock = _has(r"\d[:.]\d\d", x) and not money
    clock |= _has(r"\d[:.]$", l) or _has(r"^:\d\d\b", r)
    clock |= _has(r"\b(?:в|к|после|до)\s*$", l) and _has(
        r"^\s*(?:утра|вечера|ночи|дня|ч(?:асов|аса)?\b)", r)
    duration = _has(r"^\s*(?:мин(?:ут\w*)?|час\w*|ч|дн\w*|день|сут\w*|недел\w*|месяц\w*)\b", r)
    dim = _has(r"^\s*(?:мм|см|км|м[²³23]?|метр\w*|кг|литр\w*|соток|кв\.?\s*м)\b", r)
    dim |= _has(r"\d\s*[xх×]\s*$", l) or _has(r"^\s*[xх×]\s*\d", r)
    dim |= _has(r"\b(?:ширина|высота|длина|площадь|размер|вес)\s*[:=]?\s*$", l)
    due = _has(r"\b(?:через|за|к|до|в течение|срок(?:ом)?)\s*$", l)
    return clock and not money, due and (clock or duration) and not money, dim and not money, duration and not money


def signals16(msgs, j, a, b) -> dict[str, float]:
    f = dict.fromkeys(_KEYS, 0.0)
    if not 0 <= j < len(msgs) or msgs[j]["side"]:
        return f

    def clean(i):
        s = msgs[i].get("text") or ""
        return _MASK.sub(lambda m: " " * len(m[0]), s).lower().replace("ё", "е")

    s = clean(j)
    if not 0 <= a < b <= len(s) or not s[a:b].strip():
        return f
    m = _NUM.search(s, a, b)
    if not m:
        return f
    full = _NUM.match(s, m.start())
    if full and not _has(r"\d", s[b:full.end()]):
        m = full
    value = _amount(m)
    end = max(b, m.end())
    x = s[a:end].strip()
    lo = hi = j
    while lo and not msgs[lo - 1]["side"]:
        lo -= 1
    while hi + 1 < len(msgs) and not msgs[hi + 1]["side"]:
        hi += 1

    def seller(i, step):
        parts = []
        while 0 <= i < len(msgs) and msgs[i]["side"]:
            parts.append(clean(i))
            i += step
        return "\n".join(parts[::step])

    def prices(text):
        return [_amount(n) for n in _NUM.finditer(text)
                if not any(_kind(text[:n.start()][-48:], n[0], text[n.end():][:48]))]

    prev, reply = seller(lo - 1, -1), seller(hi + 1, 1)
    before = "\n".join(clean(i) for i in range(lo, j))
    after = "\n".join(clean(i) for i in range(j + 1, hi + 1))
    left, right = s[:a], s[end:]
    if not left.strip() and before and not prices(before.split("\n")[-1]):
        left = before.split("\n")[-1] + " "
    if not right.strip() and after and not prices(after.split("\n")[0]):
        right = " " + after.split("\n")[0]
    clock, due, dim, duration = _kind(left[-64:], x, right[:64])
    f.update(clock_time=clock, deadline=due, dimension=dim, duration=duration)
    cut = r"[!?;\n]|\.(?!\d)|\b(?:но|зато|сейчас|теперь|а я|а вы)\b"
    l = re.split(cut, left[-160:])[-1]
    r = re.split(cut, right[:160])[0]
    l = re.split(r"\d", l)[-1].strip()
    r = re.split(r"\d", r)[0].strip()
    t = f"{l} @ {r}".strip()
    question = _has(r"^[^.!?\n]{0,80}\?", right) or "?" in s[max(0, a-12):a]
    nonprice = clock or dim or duration

    pay = _has(r"\b(?:заплачу|оплачу|доплачу|дам|даю|плачу|готова? (?:дать|платить|оплатить|заплатить))\b", t)
    order = _has(r"\b(?:сделаете|возьметесь|приедете|сможете|выполните|почините|доставите|нанять|заказать)\b", t)
    worker = _has(r"\b(?:сделаю|выполню|возьмусь|починю|приеду|работаю|беру за|мои услуги|мой тариф)\b", t)
    wage = _has(r"\b(?:зарплат\w*|оклад\w*|ставка за смену|на руки|сколько платите|мне заплатите|хочу получать)\b", t)
    item = _has(r"\b(?:продам|продаю|сдам в аренду|отдам за|могу продать|купите у меня)\b", t)
    advice = _has(r"\b(?:посоветуйте|как думаете|стоит ли|реально ли найти|нормальная ли цена|сколько просить|не дорого ли)\b", t)
    paid = _has(r"\b(?:заплатил[аи]?|оплатил[аи]?|перевел[аи]?|внес(?:ла|ли)?|отдал[аи]?)\b", t)
    paid &= not _has(r"\bбы\b", t)
    past = _has(r"\b(?:раньше|в прошлый раз|в прошлом году|до этого|тогда|уже делали|обошлось|платил[аи]?)\b", t)
    third = _has(r"\b(?:другие|другой мастер|мне предложили|мне насчитали|нашел за|у других|конкуренты)\b", t)
    neg = _has(r"\b(?:не дам|не заплачу|не готова? платить|не могу предложить|не потяну|дорого для меня)\b", t)
    budget = _has(r"\b(?:бюджет\w*|лимит|максимум|потолок|рассчитываю на|могу выделить|уложиться в|не больше)\b", t)
    rate = _has(r"\bпо\s*$", l) or _has(
        r"(?:^|[\s/])(?:за |в |на )?(?:час|день|смену|штуку|метр|кв\.?\s*м|чел\w*|выезд|рейс)\b", r)
    rate |= _has(r"\b(?:за час|за штуку|за метр|в час|за смену)\s*[-—:]?\s*$", l)
    total = _has(r"\b(?:итого|всего|за все|за весь объем|за всю работу|общая сумма|под ключ|в сумме)\b", t)
    total |= _has(r"^\s*за\s+\d+\s*(?:шт|час|дн|метр|чел|рейс)", right)

    for name, noun in (("materials", r"(?:материал\w*|расходник\w*|запчаст\w*)"),
                       ("travel", r"(?:дорог\w*|проезд\w*|выезд\w*|бензин\w*|доставк\w*)")):
        extra = _has(rf"\b(?:без|плюс|отдельно за)\s+{noun}\b|{noun}\s+отдельно", t)
        inc = _has(rf"\b(?:с|вместе с|с учетом|включая|включены?)\s+(?:вашими\s+)?{noun}\b", t)
        inc |= _has(rf"\b{noun}\s+(?:включен\w*|вход\w*|в цене)", t)
        f[name + "_included"] = inc and not extra
        f[name + "_extra"] = extra

    quotes = set(prices(prev))
    repeat = value in quotes and not nonprice
    lower = len(quotes) == 1 and value < next(iter(quotes)) and not nonprice
    clarify = _has(r"\b(?:это|правильно понял[аи]?|вы сказали|входит|включено|точно|с материалами|с выездом)\b", t)
    propose = _has(r"\b(?:предлагаю|давайте|устроит|согласны|можно за|а за|сойдет|возьмете)\b", t)
    propose |= _has(r"\bза\s*$", l) and question and lower
    blocked = nonprice or worker or wage or item or advice or paid or past or third or neg
    live = (pay or order or propose or budget) and not blocked
    clarification = repeat and (clarify or question) and not (pay or propose)
    live &= not clarification

    reply_nums = set(prices(reply))
    later = prices(s[end:] + "\n" + after)
    grounded = not later or (value in reply_nums and value not in later)
    answer = reply.strip()[:240]
    refusal = _has(r"\b(?:нет|мало|не устроит|не подходит|не согласен|не смогу|не возьмусь|не сделаю|не поеду|слишком дешево|не готов)\b", answer)
    accept = _has(r"\b(?:договорились|согласен|согласна|устраивает|подходит|сделаю|возьмусь|приеду)\b", answer)
    accept |= _has(r"(?:^|\n)\s*(?:да|ок|окей|хорошо|ладно|давайте|можно)\s*(?:[!.,\n]|$)", answer)
    eligible = grounded and not (blocked or clarification or repeat)
    accept &= eligible and not refusal and not (reply_nums - {value}) and "?" not in answer
    refusal &= eligible
    bare = _has(r"^(?:(?:а |может )?за )?@\s*[\s?!.,]*$", t)
    f.update(client_payment=pay and not neg, client_order=order, worker_offer=worker,
             wage_request=wage, own_item=item, seller_repeat=repeat,
             quote_clarification=clarification, lower_than_quote=lower,
             explicit_counter=lower and live, unit_rate=rate and not nonprice,
             subtotal=total and not nonprice, advice=advice, seller_accept=accept,
             seller_refuse=refusal, confirmed_ellipsis=bare and accept,
             rejected_ellipsis=bare and refusal, budget=budget, already_paid=paid,
             previous_deal=past, live_bid=live, third_party_price=third, negated_bid=neg)
    return {k: float(bool(v)) for k, v in f.items()}


if __name__ == '__main__':
    class TestSignals(unittest.TestCase):
        def sig(self, text, amount, prev=(), after=(), occurrence=0):
            msgs = [{"side": True, "text": p} for p in prev]
            msgs.append({"side": False, "text": text})
            msgs.extend({"side": side, "text": s} for side, s in after)
            a = list(re.finditer(re.escape(amount), text))[occurrence].start()
            return signals16(msgs, len(prev), a, a + len(amount))

        def test_roles(self):
            for text, key in [("Сделаю за 800", "worker_offer"), ("Продам за 800", "own_item"),
                              ("Зарплата 800 на руки", "wage_request"), ("Уже оплатил 800", "already_paid"),
                              ("Как думаете, стоит ли за 800?", "advice"), ("Не дам 800", "negated_bid")]:
                f = self.sig(text, "800")
                self.assertTrue(f[key] and not f["live_bid"], text)
            self.assertTrue(self.sig("За 800 сделаете?", "800")["client_order"])

        def test_turns(self):
            p = ("Цена 2 тыс.", "С выездом")
            self.assertTrue(self.sig("Это 2000 с выездом?", "2000", p)["quote_clarification"])
            self.assertTrue(self.sig("А за 1500?", "1500", p)["explicit_counter"])
            self.assertTrue(self.sig("1500?", "1500", p, [(True, "Да"), (True, "Договорились")])["confirmed_ellipsis"])
            self.assertTrue(self.sig("1500", "1500", p, [(True, "Нет, мало")])["rejected_ellipsis"])
            self.assertFalse(self.sig("1500", "1500", p, [(False, "Или 1700"), (True, "Да")])["seller_accept"])

        def test_scope(self):
            s = r"<тел 700> \u0700 раньше платил 700, сейчас дам 700"
            self.assertFalse(any(self.sig(s, "700", occurrence=1).values()))
            self.assertTrue(self.sig(s, "700", occurrence=2)["previous_deal"])
            self.assertTrue(self.sig(s, "700", occurrence=3)["live_bid"])
            for text, key in [("За 12 часов", "deadline"), ("К 12:30", "clock_time"),
                              ("12 см", "dimension"), ("12 за час", "unit_rate"),
                              ("12 за все", "subtotal"), ("Бюджет 12 с дорогой", "travel_included"),
                              ("12 без материалов", "materials_extra")]:
                self.assertTrue(self.sig(text, "12")[key], text)

    unittest.main()
