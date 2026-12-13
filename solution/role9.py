"""role9.py — conservative Russian Services buyer/seller role detection."""
import json
import re
from collections import defaultdict


def _rx(pattern):
    return re.compile(r"\b(?:" + pattern + r")\b", re.I)


_MASK = re.compile(r"<[^>]*>|\\u[0-9a-fA-F]{4}", re.I)
_SPEND = _rx(
    r"куплю|покупаю|приобрету|заберу|возьму|беру|закажу|заплачу|доплачу|"
    r"оплачу|дам|даю|бюджет\w*|предлагаю|могу предложить|"
    r"(?:готов[аы]?|могу|хочу|согласен|смогу)\s+(?:\w+\s+){0,4}"
    r"(?:отдать|дать|заплатить|потратить|купить|забрать|взять|оплатить)|"
    r"продадите|продаете|отдадите|уступите|скинете|сделаете|привезете|"
    r"мне нужно купить|хочу приобрести|ищу|вы продаете"
)
_FEE = _rx(
    r"за (?:работу|услугу|доставку|ремонт|установку|замену|перевозку|"
    r"выезд|диагностику|оценку|оформление|аренду|час|смену)|"
    r"(?:стоимость|цена) (?:работы|услуг\w*|ремонта|доставки|оценки)|"
    r"ваша комиссия|размер комиссии|комиссионные|в аренду|посуточно"
)
_SELL = _rx(
    r"продаю|продам|продаем|продали бы вам|"
    r"(?:хочу|хотел[аи]? бы|хотел[аи]?|готов[аы]?|могу|планирую|решил[аи]?|"
    r"собираюсь|нужно|можно)\s+(?:\w+\s+){0,4}продать|"
    r"продать (?:вам|у вас)|вам продать|предлагаю вам купить|"
    r"сдать (?:вам|у вас|на выкуп|на комиссию|в скупку|на лом)|"
    r"сдаю на лом|на реализацию|на комиссию|на выкуп|в скупку"
)
_BUYBACK = _rx(
    r"выкупаете|выкупите|выкупали|скупаете|скупите|скупаете ли|"
    r"занимаетесь (?:выкупом|скупкой)|интересует (?:выкуп|скупка)|"
    r"вы (?:покупаете|купите)|покупаете ли|купите у меня|"
    r"у меня (?:купите|выкупите|заберете)|"
    r"(?:готовы|сможете|можете) (?:\w+ ){0,3}(?:выкупить|купить у меня)|"
    r"(?:почем|по чем|по какой цене) (?:\w+ ){0,2}(?:принимаете|скупаете|покупаете)"
)
_PAYOUT = _rx(
    r"(?:сколько|что|какую сумму|какую цену|скока) (?:\w+ ){0,5}"
    r"(?:дадите|даете|предложите|заплатите|выплатите|можете дать|"
    r"готовы дать|готовы заплатить|можете предложить|готовы предложить)|"
    r"(?:дадите|предложите|заплатите) (?:мне|за него|за нее|за них|за это)|"
    r"сколько (?:я )?(?:получу|получится на руки)|"
    r"сколько (?:вы )?(?:готовы|можете) (?:\w+ ){0,3}дать|"
    r"за сколько (?:вы )?(?:выкупите|купите|заберете)"
)
_FLOOR = _rx(
    r"(?:меньше|ниже|дешевле) (?:\w+ ){0,4}не (?:отдам|продам|сдам)|"
    r"(?:хочу|хотел[аи]? бы|рассчитываю) (?:\w+ ){0,3}получить|"
    r"(?:мне|хочу|получить) (?:\w+ ){0,3}на руки|"
    r"(?:за него|за нее|за них|за все|за это) (?:я )?(?:хочу|прошу|хотел[аи]? бы)|"
    r"(?:хочу|прошу|хотел[аи]? бы) за (?:него|нее|них|это|все)"
)
_TAKE = _rx(
    r"(?:забирайте|заберете|выкупите|купите|отдам|продам) (?:\w+ ){0,3}за сумма|"
    r"за сумма (?:\w+ ){0,3}(?:заберете|забирайте|выкупите|купите|отдам)|"
    r"сумма (?:\w+ ){0,2}(?:дадите|заплатите|предложите)|"
    r"(?:дадите|заплатите|выплатите) (?:мне )?сумма"
)
_OBJECT = _rx(
    r"телефон\w*|смартфон\w*|айфон\w*|iphone\w*|samsung\w*|ноут\w*|"
    r"планшет\w*|компьютер\w*|видеокарт\w*|техник\w*|телевизор\w*|"
    r"монет\w*|коллекци\w*|купюр\w*|значк\w*|золот\w*|серебр\w*|"
    r"лом\w*|металл\w*|медь|меди|алюмини\w*|латун\w*|аккумулятор\w*|"
    r"авто\w*|машин\w*|мотоцикл\w*|диск\w*|шин\w*|колес\w*|"
    r"катализатор\w*|запчаст\w*|мебел\w*|часов|часы|антиквариат\w*"
)
_OWNER = _rx(
    r"у меня|есть у меня|имеется|мой|моя|мое|мои|свой|свою|свои|"
    r"в наличии|в хорошем состоянии|в отличном состоянии|б у|бу|"
    r"не работает|разбит\w*|биты[йе]|без коробки|с документами|пробег\w*"
)
_APPRAISE = _rx(
    r"оцените|можете оценить|во сколько оцените|интересно вам|вам интересно|"
    r"интересует вас|возьмете|принимаете|заберете|покупаете|хочу сдать|"
    r"можно сдать|хотел[аи]? бы сдать|почем берете|за сколько возьмете"
)
_COMPANY = _rx(
    r"выкупаем|скупаем|покупаем|купим у вас|выкупим|готовы выкупить|"
    r"готов купить|готов забрать|могу купить|могу забрать|"
    r"сколько (?:вы )?(?:хотите|просите|хотели бы получить)|"
    r"за сколько (?:\w+ ){0,3}(?:продадите|отдадите|продаете|продать)|"
    r"какую сумму (?:вы )?(?:хотите|рассчитываете получить)|"
    r"больше (?:\w+ ){0,3}дать не можем|привозите на оценку"
)
_INSPECT = _rx(
    r"(?:пришлите|скиньте|отправьте) (?:\w+ ){0,3}(?:фото|фотографии|видео)|"
    r"какая модель|какой пробег|в каком состоянии|есть документы|"
    r"после осмотра|после оценки|привозите|можем предложить"
)
_ASK = _rx(
    r"хочу|хотел[аи]?|прошу|минимум|минимально|хотя бы|на руки|"
    r"не меньше|не ниже|не менее|рассчитывал[аи]?|рассчитываю|моя цена"
)


def _turns(row):
    payload = json.loads(row["payload"])
    return [(bool(m["side"]), _MASK.sub(lambda x: " " * len(x[0]), m.get("text") or ""))
            for m in payload]


def _norm(s):
    return " ".join(re.sub(r"[^\w]+", " ", s.lower().replace("ё", "е")).split())


def _classify(turns, i, start, end):
    original = turns[i][1]
    here = _norm(original[:start] + " сумма " + original[end:])
    if _SPEND.search(here) or _FEE.search(here):
        return ""
    for code, rule in (("sell", _SELL), ("buyback", _BUYBACK), ("payout", _PAYOUT),
                       ("floor", _FLOOR), ("handover", _TAKE)):
        if rule.search(here):
            return code
    nearby = turns[max(0, i - 6):i] + turns[i + 1:i + 3]
    buyer = [_norm(t) for side, t in nearby if not side]
    seller = [_norm(t) for side, t in nearby if side]
    if any(_SPEND.search(t) or _FEE.search(t) for t in buyer):
        return ""
    brief = len(here.split()) <= 7
    asking = bool(_ASK.search(here))
    if not (brief or asking or _APPRAISE.search(here)):
        return ""
    own = any(_OWNER.search(t) for t in buyer + [here])
    obj = any(_OBJECT.search(t) for t in buyer + [here])
    appraisal = any(_APPRAISE.search(t) for t in buyer + [here])
    company = any(_COMPANY.search(t) for t in seller)
    inspection = any(_INSPECT.search(t) for t in seller)
    if any(r.search(t) for t in buyer for r in (_SELL, _BUYBACK, _PAYOUT, _FLOOR)):
        return "sale_context"
    if company and (brief or asking or own or appraisal):
        return "company_bid"
    if obj and own and appraisal and (asking or brief or inspection):
        return "owned_item"
    if obj and own and inspection and asking:
        return "appraisal_floor"
    return ""


def reasons(row, price):
    if str(row.get("vertical", "")).strip().lower() not in {"services", "услуги"}:
        return ""
    if price is None or str(price) in {"", "NONE"}:
        return ""
    turns = _turns(row)
    literal = str(price)
    pattern = (r"(?<!\d)" if literal[0].isdigit() else "") + re.escape(literal)
    pattern += r"(?!\d)" if literal[-1].isdigit() else ""
    hits = [(i, m.start(), m.end()) for i, (side, t) in enumerate(turns)
            if not side for m in re.finditer(pattern, t)]
    codes = [_classify(turns, *hit) for hit in hits]
    return codes[0] if codes and all(codes) else ""


def apply(rows, data, pred):
    keys, raw, _, _ = data
    candidates = defaultdict(list)
    for key, literal in zip(keys, raw):
        candidates[str(key)].append(str(literal))
    result = dict(pred)
    for key, price in pred.items():
        k = str(key)
        if k in rows and str(price) in candidates.get(k, ()) and reasons(rows[k], price):
            result[key] = "NONE"
    return result


if __name__ == "__main__":
    import unittest

    class RoleTests(unittest.TestCase):
        def row(self, *texts):
            return dict(vertical="Services", payload=json.dumps(
                [dict(side=bool(i % 2), text=t) for i, t in enumerate(texts)]))

        def test_positive(self):
            p = str(10 ** 4)
            for chat in [(f"Продам свой телефон за {p}",),
                         ("Вы скупаете монеты?", "Да, сколько хотите?", p),
                         ("У меня есть медь, принимаете?", "Да", f"Хотя бы {p}"),
                         ("Сколько дадите за машину?", "Ваши ожидания?", p),
                         (f"Меньше {p} не отдам",), (f"За {p} заберёте?",),
                         ("Хочу сдать на комиссию", None, f"На руки {p}")]:
                with self.subTest(chat=chat):
                    self.assertTrue(reasons(self.row(*chat), p))

        def test_negative(self):
            p = str(10 ** 4)
            for t in (f"Готов отдать {p}", f"За него могу отдать {p}",
                      f"Мой бюджет {p}", f"За {p} отдадите?",
                      f"Возьмёте {p} за работу?", f"Куплю за {p}"):
                self.assertFalse(reasons(self.row(t), p))
            self.assertFalse(reasons(self.row(f"Продам <{p}>", p), p))
            self.assertFalse(reasons(self.row(r"Продам \u0430"), "0430"))
            self.assertFalse(reasons(self.row(f"Куплю за {p}", None, f"Продам за {p}"), p))

        def test_apply(self):
            p = str(10 ** 4)
            rows = {k: self.row(f"Продам за {p}") for k in "abc"}
            rows["b"]["vertical"] = "Goods"
            pred = dict(a=p, b=p, c="NONE")
            self.assertEqual(apply(rows, (list(rows), [p] * 3, [], []), pred),
                             dict(a="NONE", b=p, c="NONE"))
            self.assertEqual(pred["a"], p)

    unittest.main()
