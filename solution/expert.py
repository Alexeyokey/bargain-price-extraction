"""Контекстные признаки цены покупателя для CatBoost и DictVectorizer.

Подключение в solve.py после вызова signals():
    structured.update(expert(messages, i, match.start(), match.end(), vertical))

Все ключи имеют префикс ex_. Порядок и типы признаков постоянны.
Словари признаков возвращаются по значению. Разбор диалога кешируется.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

try:
    from words import WORDS as _WORDS, word_amount as _word_amount
except ImportError:
    _WORDS = ""
    _word_amount = None


def _word(pattern):
    return re.compile(r"(?<!\w)(?:" + pattern + r")").search


def _left(pattern):
    return re.compile(r"(?<!\w)(?:" + pattern + r")$").search


def _right(pattern):
    return re.compile(r"^(?:" + pattern + r")").search


def _rules(**patterns):
    return tuple((name, _word(pattern)) for name, pattern in patterns.items())


def _flags(rules, text):
    return {name: bool(search(text)) for name, search in rules}


_NUM = r"\d+(?:(?:[.,]\d+)|(?:[ ’'\u00a0\u202f]\d{3}(?!\d)))*"
_RUB = r"(?:руб(?:лей|ля|ль)?|р|₽)"
_UNIT = (
    r"(?:миллион(?:а|ов)?|мил|млн|мл|лям(?:а|ов)?|"
    r"тыщ|тыс(?:яч[аиу]?)?|[кk]{1,2}|т)"
)
_PRICE = _NUM + rf"(?:[^\S\n]*(?:т\. *р\.|{_UNIT}(?:\.?[^\S\n]*{_RUB})?|{_RUB})(?![а-яa-z]))?"
_SCAN = re.compile(_PRICE + ("|" + _WORDS if _WORDS else ""), re.I)
_NUMBER = re.compile(_NUM)
_MASK = re.compile(r"<[^>]*>")
_SPACE = re.compile(r"\s+")
_PLAIN = re.compile(r"[^а-яa-z0-9₽%]+")
_BREAK = re.compile(r"[\n!?;…]+|(?<!\bр)(?<!\bт)(?<!\bг)\.(?=\s|$)")
_CONTRAST = re.compile(
    r"(?:[,;]\s*)?\b(?:но|зато|а вот|а если|вместо|хотя|однако|"
    r"тогда как|либо|или же)\b"
)
_CURRENCY = re.compile(
    r"(?:₽|руб(?:ль|ля|лей|ли|л)?\.?|р\.?|рф|рублей|рубля|"
    r"рубль|рубли|рупий|рупии|деревянных|целковых|рэ|рябчиков)(?!\w)"
)
_SCALE = re.compile(
    r"(?:тыс(?:яч\w*)?|тыщ\w*|т\.?\s*р\.?|тр|[кk]{1,2}|"
    r"лям\w*|млн\w*|миллион\w*|мил|мл|т)(?![а-яa-z])"
)
_SLANG = _right(
    r"(?:косар\w*|косых|штук\w*|тысяч\w*|тыщ\w*|ка\b|"
    r"рублик\w*|рубл\w*|лям\w*|миллион\w*|тыров|тыр\b|"
    r"т[ ]?р\b|руб\b|рубчиков|баксов|доллар\w*|евро\b|рубл[еия]й?)"
)
_MILLION = re.compile(r"(?:млн?|миллион|мил\b|лям|[кk]{2})")
_THOUSAND = re.compile(r"(?:тыс|тыщ|[кk]|^т(?:р|$)|косар|тыр)")
_DIGIT_GROUP = re.compile(r"[ '’]")
_GROUP_DOT = re.compile(r"[.,](?=\d{3}(?:[.,]|$))")
_REPEAT_DIGITS = re.compile(r"^(\d)\1{2,}$")
_NATIVE_MONEY = re.compile(
    r"тысяч|тыщ|миллион|лям|косар|рубл|полтор[аы]|сот(?:ня|ни|ен)"
)


def _norm(text):
    return (text or "").lower().replace("ё", "е").replace(
        "\u00a0", " "
    ).replace("\u202f", " ")


def _plain(text):
    return _PLAIN.sub(" ", text).strip()


def _mask(text):
    return _MASK.sub(lambda m: " " * len(m[0]), text)


def _parse(raw):
    match = _NUMBER.search(raw)
    if not match:
        value = 0.0
        if _word_amount is not None:
            try:
                value = float(_word_amount(raw) or 0)
            except (TypeError, ValueError, OverflowError):
                pass
        if not math.isfinite(value) or value < 0:
            value = 0.0
        return min(value, 1e15), "", "", 1

    number = _DIGIT_GROUP.sub("", match[0])
    number = _GROUP_DOT.sub("", number)
    tail = raw[match.end():].strip()
    compact = re.sub(r"[\s.]", "", tail)
    try:
        value = float(number.replace(",", "."))
    except (ValueError, OverflowError):
        value = 0.0

    scale = 1
    if _MILLION.match(compact):
        scale = 1000000
    elif _THOUSAND.match(compact):
        scale = 1000

    if not math.isfinite(value):
        value = 0.0
    return min(value * scale, 1e15), number, tail, scale


# Признаки речевого акта. Используются отдельно для реплики,
# ближайшей части фразы и непрерывной серии сообщений одного автора.
_INTENT = _rules(
    pay=(
        r"заплачу|заплатил(?:а)? бы|оплачу|оплатил(?:а)? бы|"
        r"плачу\b|могу (?:вам )?(?:дать|предложить|заплатить|оплатить|"
        r"выделить|наскрести|перевести)|готов\w* (?:вам )?"
        r"(?:дать|предложить|платить|заплатить|оплатить|отдать|выделить|"
        r"потратить|перевести)|дам\b|даю\b|дал(?:а)? бы\b|"
        r"предлагаю|предложу|мое предложение|моя цена|мой ценник|"
        r"моя ставка|могу предложить|с меня\b|оплата с меня"
    ),
    buy=(
        r"забер(?:у|ем|ете ли)|забира(?:ю|ем|л бы)|забрал(?:а|и)? бы|"
        r"возьм(?:у|ем)|взял(?:а|и)? бы|куп(?:лю|им|ил(?:а|и)? бы)|"
        r"бер(?:у|ем)\b|приобрет(?:у|ем)|готов\w* (?:купить|брать|"
        r"взять|забрать|приобрести|подъехать|приехать|заказать)|"
        r"закаж(?:у|ем)|заказал(?:а|и)? бы|оформлю|забронирую|"
        r"буду брать|прямо сейчас заберу"
    ),
    sell_request=(
        r"отда(?:дите|шь|ете|ть сможете|л бы)|отпустите|"
        r"продад(?:ите|ишь)|прода(?:ете|шь)|продать готовы|"
        r"уступ(?:ите|ишь|ать готовы)|скине(?:те|шь)|"
        r"сбросите|подвинетес|подвинут(?:ься|ся)|"
        r"снизите|отпустишь|рассмотр(?:ите|ишь|ели бы)|"
        r"готовы (?:отдать|продать|уступить|рассмотреть)"
    ),
    service_request=(
        r"сделае(?:те|шь)|сможе(?:те|шь)|возьме(?:тесь|шься)|"
        r"возьметесь|согласитесь|справитесь|уложитесь|"
        r"получится ли у вас|готовы (?:сделать|взяться|выполнить|"
        r"приехать|поехать|отвезти|перевезти|по[ве]зти)|"
        r"выполните|почините|отремонтируете|установите|"
        r"поставите|соберете|разберете|снимете|замените|"
        r"подключите|настроите|поменяете|проведете|поклеите|"
        r"покрасите|пострижете|подстрижете|приберете|уберете|"
        r"приедете|подъедете|выедете|поедете|съездите|"
        r"повезете|отвезете|довезете|привезете|перевезете|"
        r"завезете|доставите|заберете|отправите|"
        r"поможете|напечатаете|напишете|нарисуете|сошьете|"
        r"сдадите|дадите в аренду|почистите|помыть сможете"
    ),
    service_job=(
        r"сделать|выполнить|заказать|починить|отремонтировать|"
        r"ремонт\w*|установ\w*|монтаж\w*|разобрать|собрать|"
        r"подключить|поменять|заменить|убрать|уборк\w*|"
        r"перевезти|отвезти|привезти|доставить|съездить|"
        r"поехать|довезти|перевозк\w*|грузчик\w*|"
        r"заняти\w*|урок\w*|сеанс\w*|работ[уыае]\b|"
        r"услуг\w*|заказ\w*|под ключ|выезд\w*|мастер\w*"
    ),
    agreement=(
        r"давайте|давай\b|договоримс|по рукам|ударим по рукам|"
        r"договорились|сойдет|пойдет\b|устроит\b|устраивает\b|"
        r"соглас(?:ны|ен|на|на ли|итесь)|нормально будет|"
        r"подойдет\b|хватит\b|достаточно будет|реально\b|"
        r"можно договориться|будет нормально|как вам\b|"
        r"вас устроит|вам подходит|вас устроило бы|согласуете"
    ),
    possibility=(
        r"можно(?: ли)?\b|возможно(?: ли)?\b|получится\b|"
        r"получилось бы|не получится ли|реально ли|может быть|"
        r"может\b|как насчет|а если|если за|если по|"
        r"а давайте|не хотите|не согласны|как смотрите на"
    ),
    ceiling=(
        r"бюджет\w*|максим(?:ум|ально)\b|мой максимум|"
        r"край(?:няя|ний)?\b|потолок\b|предел\b|лимит\b|"
        r"не больш(?:е|е чем)|не более|не выше|не превышая|"
        r"не дороже|до скольки можно|уложи(?:ться|мся|тесь|ть)|"
        r"в пределах|ограничен\w*|все что есть|все что могу|"
        r"больше не могу|на большее|больше нет|только столько|"
        r"выше не потяну|потяну\b|могу потратить|рассчитыва\w*|"
        r"рассчит[ыа]\w* на|ориентируюсь на|планир\w* (?:на|потратить)|"
        r"хотел\w* уложиться|хотелось бы (?:до|за|в пределах)|"
        r"сумма на руках|в наличии есть|есть на руках|на руках|"
        r"располагаю|у меня (?:всего|только|есть)|есть только"
    ),
    discount=(
        r"торг\w*|поторг\w*|скидк\w*|скинете|скинуть|"
        r"уступ\w*|подвин\w*|сбро[сш]\w*|сниз\w*|"
        r"подешевле|дешевле|минимальн\w* цен|"
        r"последн\w* цен|крайн\w* цен|окончательн\w* цен|"
        r"цен[уе] (?:обсудим|обсуждаете|снизите)"
    ),
    expensive=(
        r"дорог(?:о|овато|ая|ой|ие)|накладно|не потяну|"
        r"не по карману|не укладыва\w*|не устраивает цена|"
        r"дороже чем|слишком много|многовато|очень много|"
        r"перебор\b|не готов\w* (?:столько|платить)|"
        r"не рассчитыва\w* на такую|не подходит по цене"
    ),
    cost_ask=(
        r"сколько\b|скок[ао]?\b|почем\b|по чем\b|"
        r"каков[аы]?\b (?:будет )?(?:цен|стоимост)|"
        r"как(?:ая|ие|ую) (?:будет |у вас |итоговая |тогда )?"
        r"(?:цен|стоимост|сумм|расценк|оплат)|"
        r"что (?:там |будет |получится )?по (?:цен|деньг|стоимост|оплат)|"
        r"что будет стоить|во что обойдется|"
        r"во сколько|как по (?:цен|деньг|стоимост)|"
        r"сориентир\w* (?:по )?(?:цен|стоимост|деньг)|"
        r"подскажите (?:пожалуйста )?(?:цен|стоимост|расценк)|"
        r"интересует (?:цен|стоимост)|"
        r"узнать (?:цен|стоимост)|просчита\w*|рассчита\w* стоимост|"
        r"цен[ау] (?:скажите|подскажите|уточните|за работу|вопроса)|"
        r"какой (?:у вас )?(?:тариф|ценник|прайс)"
    ),
    cost_statement=(
        r"сто(?:ит|ят|имость|ило|ила|ил)\b|будет стоить|"
        r"обойдется|обошл(?:ось|ись)|выходит\b|получается\b|"
        r"выйдет\b|цен(?:а|у|е|ник|ы|ой)\b|расценк\w*|"
        r"тариф\w*|прайс\w*|оплата\b|платить\b|"
        r"за работу|за услугу|по деньгам|сумм[ауые]\b"
    ),
    clarification=(
        r"правильно (?:я )?понял\w*|верно\b|я так понимаю|"
        r"то есть|тоесть|получается|выходит|это (?:за|с|на|вместе|уже)|"
        r"входит (?:ли|в)|включен\w*|включая|с учетом|"
        r"все вместе|это (?:цена|стоимость)|это только|"
        r"это как|это сколько|имеете в виду|"
        r"такая цена|цена (?:актуальна|верная|реальная|указана)|"
        r"актуальн\w* (?:цена|стоимость)|цена за что|за что\b|"
        r"не ошибл\w*|не опечатка|действительно\b|на самом деле"
    ),
    advertised=(
        r"объявлен\w*|обьявлен\w*|описани\w*|"
        r"написан\w*|указан\w*|в профиле|на сайте|на авито|"
        r"в карточке|на фото|в заголовке|стоит цена|"
        r"у вас (?:же )?(?:написано|стоит|цена|указано)|"
        r"вы (?:же )?(?:писали|написали|говорили|сказали|озвучили|"
        r"предлагали|обещали|назвали|просите|хотите)|"
        r"ваша цена|по вашей цене|ваш ценник|откуда (?:такая )?цена"
    ),
    external=(
        r"мне (?:уже )?(?:предлагал\w*|предлагают|сделал\w*|"
        r"делали|сказали|насчитали|объявили|озвучили|посчитали)|"
        r"наш(?:ел|ла|ли)\b|видел\w* (?:за|по)|"
        r"в другом месте|у других|другие (?:делают|предлагают)|"
        r"другой (?:мастер|сервис|продавец)|у конкурентов|"
        r"в магазин\w*|на рынке|в салоне|на озон\w*|на маркетплейс\w*|"
        r"раньше\b|прошл\w* раз|вчера (?:сказали|предлагали)|"
        r"покупал\w*|брал(?:а|и)?\b|платил(?:а|и)?\b|"
        r"заплатил(?:а|и)?\b|отдавал(?:а|и)?\b|"
        r"сдавал(?:а|и)?\b|обошлось|приобретал\w*|"
        r"нов(?:ый|ая|ое|ые) сто\w*|сейчас стоит"
    ),
    delivery=(
        r"достав\w*|пересыл\w*|отправ\w*|почт\w*|курьер\w*|"
        r"сдэк\w*|сдек\w*|cdek|авито д\w*|самовывоз\w*|"
        r"транспортн\w* компан\w*|доставкой|доставку"
    ),
    extra=(
        r"доплат\w*|предоплат\w*|аванс\w*|задат\w*|"
        r"залог\w*|депозит\w*|комисси\w*|рассрочк\w*|"
        r"первоначальн\w* взнос|первый взнос|остаток|"
        r"частями|в месяц по|плюс\b|дополнительно|сверху\b|"
        r"процент\w*|на бензин|за бензин|за выезд|на дорогу|"
        r"на материал\w*|за материал\w*|расходник\w*"
    ),
    cash=(
        r"налич\w*|налом\b|нал[а-я]?\b|налик\w*|живые деньги|"
        r"на руках|без ипотеки|сразу оплачу|оплачу сразу|"
        r"сразу заберу|сегодня заберу|прямо сейчас|хоть сегодня|"
        r"без торга заберу|быстрая сделка|выйти на сделку"
    ),
    realty_buy=(
        r"сним(?:у|ем|ал бы|ала бы)|снял(?:а|и)? бы|"
        r"аренд(?:ую|уем|овать готовы|овал бы)|"
        r"готов\w* (?:снять|арендовать|заселиться|заехать|"
        r"въехать|купить|выйти на сделку)|"
        r"заселимс|заед(?:у|ем)|въед(?:у|ем)|"
        r"рассматрива(?:ю|ем) (?:варианты|объекты|квартир|дом)|"
        r"ищ(?:у|ем) (?:квартир|жилье|дом|комнат|вариант)|"
        r"хотим снять|хочу снять|хотел\w* снять|"
        r"на длительн\w* срок|на долгий срок|долгосрочно"
    ),
    realty_terms=(
        r"аренд\w*|квартир\w*|комнат\w*|жиль\w*|"
        r"сдае\w*|сдает\w*|сдаст\w*|посуточ\w*|"
        r"за месяц|в месяц|за сутки|в сутки|за ночь|"
        r"коммунал\w*|счетчик\w*|к[уy]\b|жкх|"
        r"ипотек\w*|маткапитал\w*|сертификат\w*|"
        r"собственник\w*|риелтор\w*|риэлтор\w*"
    ),
    trade=(
        r"обмен\w*|поменяться|бартер\w*|трейд\w*|trade\b|"
        r"меняю\b|меняемся|с моей доплатой|с вашей доплатой"
    ),
    scheduling=(
        r"когда\b|во сколько|к которому часу|к какому времени|"
        r"время\b|по времени|свободн\w*|записа\w*|"
        r"запись\b|окошк\w*|после обеда|утром\b|"
        r"вечером\b|завтра\b|послезавтра\b|сегодня\b|"
        r"в понедельник|во вторник|в среду|в четверг|"
        r"в пятницу|в субботу|в воскресенье|выходн\w*"
    ),
)

_DIALOG = _rules(
    ask_bid=(
        r"предлагайте|предложите (?:свою )?цену|"
        r"ваш(?:а|е|и)? (?:цен|предложен|бюджет|вариант)|"
        r"какой (?:у вас )?бюджет|на какой бюджет|"
        r"сколько (?:вы )?(?:готовы|дадите|даете|предлагаете|"
        r"предложите|заплатите|хотите|можете|рассчитываете)|"
        r"за сколько (?:вы )?(?:хотите|возьмете|заберете|готовы)|"
        r"на (?:что|сколько|какую сумму) (?:вы )?рассчитываете|"
        r"в какую сумму (?:хотите|планируете)|"
        r"какую (?:цену|сумму) (?:вы )?(?:предлагаете|хотите|готовы)|"
        r"что (?:вы )?(?:предложите|предлагаете)|"
        r"какая цена (?:вас )?устроит|назовите (?:свою )?цену|"
        r"каков[аы]? (?:ваш|ваше)|сколько дадите"
    ),
    ask_detail=(
        r"сколько (?:штук|человек|метров|часов|дней|суток|комнат|"
        r"этажей|квадратов|км|тонн|кило|мест|лет|единиц|гостей)|"
        r"какой (?:объем|размер|вес|адрес|метраж|этаж|год|пробег)|"
        r"какая (?:площадь|длина|высота|ширина|дата)|"
        r"какие (?:размеры|даты|габариты)|"
        r"откуда|куда (?:везти|ехать|доставка)|"
        r"на сколько (?:дней|часов|человек|суток)|"
        r"на какое (?:время|число)|на когда|"
        r"уточните (?:адрес|размер|количество)|"
        r"пришлите (?:фото|размер|адрес)|"
        r"что (?:нужно|требуется) (?:сделать|перевезти)|"
        r"какой у вас|сколько вас"
    ),
    firm=(
        r"без торга|торга нет|не торгуюсь|не торгуемся|"
        r"цена (?:окончательная|последняя|фиксированная|крайняя)|"
        r"последняя цена|ниже (?:не|уже)|дешевле не|"
        r"не (?:уступлю|скину|отдам|продам|снижу)|"
        r"минимум\b|минимальная цена|край\b|меньше не|"
        r"и так дешево|цена и так|скидок нет"
    ),
    refuse_price=(
        r"мало\b|маловато|очень дешево|дешево слишком|"
        r"слишком дешево|за такие деньги|за эти деньги|"
        r"за такую (?:сумму|цену)|за столько|"
        r"не (?:поеду|повезу|возьмусь|сделаю|отдам|продам|"
        r"сдам|согласен|согласна|готов|интересно|интересует|"
        r"устраивает|подойдет|пойдет|выгодно|серьезно)|"
        r"не получится|не смогу|не выйдет|не хватит|"
        r"смешно\b|шутите|издеваетесь|сами (?:сделайте|попробуйте)|"
        r"ищите (?:другого|дешевле)|бесплатно|даром|"
        r"себестоимост\w*|в минус|один бензин|только бензин|"
        r"не окуп\w*|даже (?:на )?бензин|не вариант"
    ),
    accept_bid=(
        r"по рукам|договорились|согласен|согласна|"
        r"меня устраивает|устроит\b|хорошо давайте|"
        r"забирайте|можете забирать|отдам\b|продам\b|"
        r"сделаю\b|поеду\b|готов сделать|давайте так|"
        r"ладно\b|давайте\b|окей\b|согласны\b"
    ),
    quote=(
        r"будет стоить|стоит\b|стоимость\b|цена\b|"
        r"обойдется|выйдет\b|получится\b|получается\b|"
        r"за (?:час|метр|штуку|квадрат|выезд|работу|смену|сутки)|"
        r"за все|под ключ|с материал\w*|без материал\w*|"
        r"минимальный заказ|работа\b|мой тариф|у нас\b|"
        r"беру за|обычно беру|ориентировочно|примерно"
    ),
    arrange=(
        r"адрес\b|пишите\b|звоните\b|приезжайте|подъезжайте|"
        r"когда (?:вам|можете|удобно)|на какое время|"
        r"когда забирать|номер телефона|скиньте (?:адрес|номер)|"
        r"куда (?:ехать|подъехать)|оформляйте|бронирую|записал"
    ),
    correction=(
        r"нет (?:это|там|цена|у нас|у меня)|"
        r"это (?:только|за|цена|без|с учетом)|"
        r"цена (?:за|от|указана)|отдельно\b|"
        r"не входит|входит\b|включено|за единицу|"
        r"за один|за одну|минималка|в объявлении|"
        r"зависит от|смотря (?:что|какой|куда)"
    ),
    confirm=(
        r"все верно|верно\b|правильно\b|да именно|"
        r"да конечно|именно так|так и есть|цена актуальна"
    ),
)

# Единицы и обстоятельства, непосредственно связанные с числом.
_QTY = _right(
    r"(?:шт(?:ук\w*)?|ед(?:иниц\w*)?|экземпляр\w*|комплект\w*|"
    r"упаков\w*|уп\b|пач\w*|короб\w*|мешк\w*|ящик\w*|"
    r"пар(?:а|ы|у)?|штук\w*|раз(?:а)?|чел(?:овек\w*)?|"
    r"люд\w*|гост\w*|взросл\w*|ребен\w*|дет\w*|"
    r"пассажир\w*|машин\w*|грузчик\w*|мест\w*|"
    r"точ(?:ек|к\w*)|ок(?:он|на)|двер\w*|лист\w*|"
    r"страниц\w*|фото\w*|заказ\w*|рейс\w*|поезд\w*|"
    r"сеанс\w*|заняти\w*|урок\w*|процедур\w*|смен\w*|"
    r"объект\w*|позици\w*|метр\w*|квадрат\w*|куб\w*|"
    r"км|километр\w*|мм|см|дм|м(?:2|3)?|кв(?: м)?|"
    r"пог(?: м)?|сот(?:ка|ок|ки)|га|гектар\w*|"
    r"грамм\w*|кг|килограмм\w*|кило|тонн\w*|"
    r"литр\w*|л|мл|квт|вт|вольт\w*|гб|gb|тб|tb|"
    r"л с|лошад\w*|процент\w*|%)\b"
)
_DURATION = _right(
    r"(?:час(?:а|ов|ик\w*)?|ч|мин(?:ут\w*)?|секунд\w*|"
    r"дн(?:я|ей|и|ем)?|день|сут(?:ки|ок)?|ноч(?:ь|и|ей)|"
    r"недел\w*|месяц\w*|мес|год(?:а|ов)?|лет|"
    r"года|утра|вечера|ночи|дня|числа|число)\b"
)
_DATE = _right(
    r"(?:янв\w*|фев\w*|марта|март|апр\w*|мая|май|июн\w*|"
    r"июл\w*|авг\w*|сент\w*|окт\w*|нояб\w*|дек\w*|"
    r"го|ого|ое|е число|числа|число)\b"
)
_ROOM = _right(
    r"(?:комн\w*|комнат\w*|квартир\w*|этаж\w*|подъезд\w*|"
    r"спальн\w*|сануз\w*|собственник\w*|взросл\w*|"
    r"дет\w*|жил\w*|спальн\w*|к квартира|к кв|ка\b|шка\b)\b"
)
_MEASURE_LEFT = _left(
    r"(?:размер\w*|ширин\w*|длин\w*|высот\w*|глубин\w*|"
    r"вес\w*|весит|объем\w*|площад\w*|метраж\w*|"
    r"расстояни\w*|количеств\w*|кол во|в количестве|"
    r"примерный вес|весом|порядка метров|диаметр\w*|"
    r"толщин\w*|габарит\w*|рост\w*|пробег\w*|"
    r"мощност\w*|модель\w*|артикул\w*|версия|серия|"
    r"возраст\w*|этаж\w*|комнат\w*|человек\w*|"
    r"нас|нам двоим|гостей|чел|человек будет|кв м|"
    r"мест будет|штук|часов|дней|суток|метров|километров)"
)
_ADDRESS_LEFT = _left(
    r"(?:дом|д|кв|квартира|корпус|корп|подъезд|этаж|"
    r"строение|стр|офис|участок|помещение|комната|"
    r"адрес|улица|ул|проспект|пр|шоссе|ш|переулок|пер|"
    r"автобус|маршрут|номер|телефон|тел|вагон|код|под номером)"
)
_TIME_LEFT = _left(
    r"(?:в|к|с|со|до|после|около|часов в|к часам|"
    r"на|утром в|вечером в|завтра в|сегодня в|"
    r"буду в|приеду в|подъеду в|время|числа|число)"
)
_TIME_STRONG_LEFT = _left(
    r"(?:часов в|к часам|утром|вечером|сегодня|завтра|"
    r"сегодня в|завтра в|завтра к|сегодня к|"
    r"послезавтра в|приеду в|подъеду в|начало в|"
    r"запись на|запишите на|после|раньше|позже)"
)
_TIME_FORMAT_LEFT = re.compile(r"(?:\d{1,2}\s*[:/]\s*|\d{1,2}\s*[.-]\s*)$")
_TIME_FORMAT_RIGHT = re.compile(r"^\s*[:/]\s*\d{1,2}(?!\d)")
_CLOCK_RAW = re.compile(r"^(?:[01]?\d|2[0-3])[.,:][0-5]\d$")
_CALENDAR_RAW = re.compile(
    r"^(?:0?[1-9]|[12]\d|3[01])[./](?:0?[1-9]|1[0-2])(?:[./]\d{2,4})?$"
)
_DIM_LEFT = re.compile(r"\d\s*(?:[xх×*+/]|на)\s*$")
_DIM_RIGHT = re.compile(r"^\s*(?:[xх×*+/]|на)\s*\d")
_RANGE_L = re.compile(r"\d\s*(?:[–—-]|до|по)\s*$")
_RANGE_R = re.compile(r"^\s*(?:[–—-]|до|по)\s*\d")
_PHONE_NEAR = re.compile(r"(?:\+?[78][ (.-]*)?\d{3}[ )-]*\d{3}[- ]*\d{2}[- ]*\d{2}")
_ID_LEFT = re.compile(r"(?:№|#|https?://\S*|[a-zа-я]\d*[-_/])\s*$")
_ATTACHED = re.compile(r"^[а-яa-z]")
_ATTACHED_LEFT = re.compile(r"[а-яa-z]$")
_MODEL_RIGHT = _right(
    r"(?:pro|max|plus|ultra|gb|гб|tb|тб|л с|г в|года выпуска|"
    r"поколени\w*|серии|версии|дюйм\w*|сантиметр\w*)\b"
)
_MODEL_LEFT = _left(
    r"(?:айфон|iphone|самсунг|samsung|xiaomi|redmi|"
    r"модель|артикул|год выпуска|размер|радиус|r|диаметр|"
    r"пробег|двигатель|мотор|кузов|выпуск|серия)"
)

# Направление связи между суммой и намерением.
_FOR = _left(r"(?:за|за все|за это|за работу|за услугу|за оба|за обе|за них|за него|за нее)")
_PER = _left(r"(?:по|из расчета|из расчета по|из расчета за)")
_TO = _left(r"(?:до|не более|не больше|не выше|не дороже|максимум|предел|потолок)")
_FROM = _left(r"(?:от|начиная от|минимум|не менее|не меньше)")
_IN = _left(r"(?:в|на|к|около|примерно|порядка|где то|в районе|в пределах)")
_IF = _left(r"(?:если|если за|если по|если до|а если|а за|ну за|тогда за|может за|давайте за)")
_BID_LEFT = _left(
    r"(?:даю|дам|дал бы|предложу|предлагаю|плачу|заплачу|оплачу|"
    r"готов|готова|готовы|могу|могу дать|могу предложить|"
    r"готов дать|готова дать|готов заплатить|готова заплатить|"
    r"моя цена|мое предложение|с меня|давай|давайте|"
    r"за сколько нет|заберу|возьму|беру|куплю|сниму|арендую|"
    r"заберу за|забрал бы за|возьму за|беру за|куплю за|"
    r"сниму за|готов за|готова за|готовы за|хочу за|"
    r"можно за|сможете за|сделаете за|отдадите за|"
    r"уступите до|продадите за|сдадите за|давайте за|"
    r"рассмотрите за|может за|договоримся на|согласны на)"
)
_LIMIT_LEFT = _left(
    r"(?:бюджет|бюджет до|бюджет в|бюджет около|бюджет у меня|"
    r"на руках|есть|есть только|только|всего|у меня есть|"
    r"у меня только|максимум|максимально|потолок|предел|"
    r"не больше|не более|не дороже|не выше|в пределах|"
    r"уложиться в|уложимся в|уложитесь в|рассчитывал на|"
    r"рассчитывала на|рассчитываю на|рассчитываем на|"
    r"могу выделить|могу потратить|готов потратить|готова потратить)"
)
_BID_RIGHT = _right(
    r"(?:устроит|устраивает|пойдет|подойдет|нормально|норм\b|"
    r"реально|возможно|можно|получится|сможете|сможешь|"
    r"сделаете|сделаешь|возьметесь|возьмешься|отдадите|"
    r"отдашь|уступите|продадите|рассмотрите|рассматриваете|"
    r"согласны|согласен|давайте|договоримся|и по рукам|"
    r"по рукам|заберу|забираю|беру\b|возьму|куплю|сниму|"
    r"даю\b|дам\b|могу дать|предлагаю|предложу|оплачу|"
    r"заплачу|приедете|поедете|отвезете|заберете|"
    r"привезете|перевезете|довезете|сдадите|хватит|"
    r"вас устроит|вам подойдет|вам нормально|как вам|"
    r"и заберу|и я заберу|и беру|и договорились|и все)"
)
_LIMIT_RIGHT = _right(
    r"(?:максимум|потолок|край\b|предел|не больше|не более|"
    r"больше нет|больше не|всего есть|есть на руках|на руках|"
    r"и все\b|только есть|это максимум|это мой потолок|"
    r"это все что есть|готов дать|могу предложить|смогу дать)"
)
_PRICE_LEFT = _left(
    r"(?:цена|цену|стоимость|стоит|стоят|будет стоить|"
    r"обойдется|выходит|получается|получится|выйдет|"
    r"цена от|стоимость от|у вас|указано|написано|"
    r"написали|вы говорили|вы сказали|вы просите|в объявлении|"
    r"в объявлении за|там за|говорили за|вы писали|"
    r"сказали|делали за|мне предлагали|мне предложили|"
    r"предлагали за|покупал за|купил за|купила за|взял за|"
    r"у других за|нашел за|нашла за|нашел по)"
)
_QUOTE_RIGHT = _right(
    r"(?:это\b|это за|за что|за час или|за штуку или|"
    r"за одного или|за двоих или|за все или|в объявлении|"
    r"написано|указано|так и есть|верно|правильно|"
    r"актуально|актуальна|реальная цена|стоит|будет стоить|"
    r"получается|выходит|с человека или|за метр или|"
    r"у вас|только работа|это с|включает|входит)"
)
_RATE_RIGHT = _right(
    r"(?:за|в|с|на)\s+(?:один |одну |одного |каждый |каждую |"
    r"каждого |квадратный |погонный )?(?:час\w*|минут\w*|"
    r"день|сут\w*|ноч\w*|месяц\w*|недел\w*|смен\w*|"
    r"рейс\w*|штук\w*|шт\b|единиц\w*|человек\w*|чел\b|"
    r"км\b|километр\w*|метр\w*|квадрат\w*|кв\b|м2\b|"
    r"м3\b|куб\w*|тонн\w*|кг\b|сеанс\w*|заняти\w*|"
    r"урок\w*|точк\w*|место|комнат\w*|выезд\w*)"
)
_TOTAL_RIGHT = _right(
    r"(?:за все|за всю|за весь|за обоих|за двоих|за троих|"
    r"за оба|за обе|за комплект|за работу|за услугу|"
    r"за заказ|под ключ|вместе|итого|в общем|в сумме|"
    r"с доставкой|с материалами|с выездом|с установкой|"
    r"с работой|с учетом|со всеми|за квартиру|с ку|"
    r"с коммуналкой|включая|наличными|налом)"
)
_TOTAL_LEFT = _left(
    r"(?:за все|за всю работу|за работу|за весь заказ|"
    r"за двоих|за обоих|за комплект|за все вместе|"
    r"всего|итого|в сумме|в общем|под ключ|все вместе|"
    r"с доставкой|с выездом|с установкой|с материалами)"
)
_DELTA_LEFT = _left(
    r"(?:скидка|скидку|скидка в|скинете|скинуть|сбросите|"
    r"уступите|подвинетесь|снизите|снизить|торг на|скинуть на|"
    r"скинете на|убавите|уберите|минус|плюс|доплата|доплатой|"
    r"доплатить|доплачу|добавлю|докину|добавить|"
    r"предоплата|аванс|задаток|залог|депозит|комиссия|"
    r"первый взнос|первоначальный взнос|разница|остаток|"
    r"дешевле на|дороже на|не хватает|не хватает всего)"
)
_DELTA_RIGHT = _right(
    r"(?:скинете|скинешь|скидк\w*|уступите|уступишь|"
    r"сбросите|скинуть|торг\b|дешевле|дороже|"
    r"доплат\w*|сверху|предоплат\w*|аванс\w*|задат\w*|"
    r"залог\w*|депозит\w*|комисси\w*|разниц\w*|"
    r"не хватает|процент\w*|взнос\w*)"
)
_DELIVERY_LEFT = _left(
    r"(?:доставка|доставку|за доставку|с доставкой за|"
    r"доставка стоит|за пересылку|пересылка|отправка|"
    r"за отправку|курьер|за курьера|за выезд|выезд|"
    r"за бензин|на бензин|на дорогу|такси|почта|за почту)"
)
_DELIVERY_RIGHT = _right(
    r"(?:за доставку|доставка\b|доставк[аиу] стоит|"
    r"за пересылку|пересылка|за отправку|за курьера|"
    r"за выезд|за бензин|на бензин|на дорогу)"
)
_REALTY_FEE_LEFT = _left(
    r"(?:залог|депозит|задаток|аванс|комиссия|"
    r"коммуналка|коммунальные|платежи|ку|счетчики|"
    r"первоначальный взнос|первый взнос|ипотека|"
    r"маткапитал|остаток по ипотеке|ежемесячный платеж)"
)
_REALTY_FEE_RIGHT = _right(
    r"(?:залог|депозит|комиссия|коммуналка|"
    r"коммунальные|по счетчикам|за коммуналку|за ку|"
    r"первоначальный взнос|ежемесячный платеж)"
)
_RENT_RIGHT = _right(
    r"(?:в месяц|за месяц|в мес|за сутки|в сутки|за ночь|"
    r"за квартиру|за комнату|на длительный|с ку|плюс ку|"
    r"с коммуналкой|без коммуналки|плюс счетчики|"
    r"с учетом коммунальных|и коммуналка)"
)
_REFUSE_LEFT = _left(
    r"(?:не дам|не отдам|не заплачу|не готов платить|"
    r"не готова платить|не могу дать|не возьму за|не куплю за|"
    r"не заберу за|дорого за|дороже|не за|не по|"
    r"даже за|не потяну|не устраивает|слишком дорого за)"
)
_REFUSE_RIGHT = _right(
    r"(?:дорого|дороговато|много\b|многовато|очень дорого|"
    r"слишком дорого|не потяну|не готов|не устраивает|"
    r"не подходит|не возьму|не дам|не буду|это дорого|это много)"
)
_BARE = re.compile(
    r"^(?:(?:здравствуйте|здравствуй|добрый день|доброе утро|"
    r"добрый вечер|привет|ну|а|тогда|может|если|за|по|"
    r"до|давайте|давай|ок|хорошо|ладно|только|примерно|"
    r"максимум|всего|в районе|рублей|рубля|руб|р|₽)\s*)*$"
)
_YES = re.compile(
    r"^(?:да|ага|угу|верно|да верно|все верно|да все верно|"
    r"да конечно|конечно|правильно|так и есть|именно|"
    r"да актуально|актуально|да да|ок|окей|хорошо)\b"
)
_NO = re.compile(
    r"^(?:нет|неа|не|нет уж|увы|к сожалению нет|нет спасибо|"
    r"спасибо нет|извините нет|боюсь что нет)\b"
)
_SHORT_NO = re.compile(
    r"^(?:нет|неа|не|нет уж|увы|к сожалению нет|нет спасибо|"
    r"спасибо нет|извините нет|не получится|не выйдет|"
    r"не могу|не смогу|дорого|мало|маловато|смешно)$"
)
_REVIEW = _word(
    r"за (?:такую|эту|указанную) цену|по (?:этой|такой) цене|"
    r"за (?:эти|такие) деньги|за столько|за эту сумму|"
    r"с вашим бюджетом|с таким бюджетом|ваше предложение"
)


@dataclass
class _Hit:
    i: int
    start: int
    end: int
    begin: int
    stop: int
    raw: str
    value: float
    number: str
    tail: str
    scale: int
    local: dict = field(default_factory=dict)
    features: dict = field(default_factory=dict)
    quality: int = 0
    grade: float = 0.0
    effective: float = 0.0


@dataclass
class _Turn:
    seller: bool
    first: int
    last: int
    text: str
    hits: list
    intent: dict
    dialog: dict
    plain: str
    anchor: object = None


def _turns(rows, forced):
    result = []
    i = 0
    while i < len(rows):
        first = i
        seller = rows[i][0]
        parts = []
        hits = []
        offset = 0

        while i < len(rows) and rows[i][0] == seller:
            original = rows[i][1]
            text = _norm(_mask(original))
            spans = [(m.start(), m.end()) for m in _SCAN.finditer(text)]
            if forced is not None and forced[0] == i:
                _, a, b = forced
                spans = [(x, y) for x, y in spans if y <= a or x >= b]
                spans.append((a, b))
                spans.sort()

            for a, b in spans:
                raw = _norm(original[a:b])
                value, number, tail, scale = _parse(raw)
                hits.append(_Hit(
                    i, a, b, offset + a, offset + b,
                    raw, value, number, tail, scale,
                ))

            parts.append(text)
            offset += len(text) + 1
            i += 1

        text = "\n".join(parts)
        plain = _plain(text)
        result.append(_Turn(
            seller, first, i - 1, text, hits,
            _flags(_INTENT, plain), _flags(_DIALOG, plain), plain,
        ))
    return result


def _local(turn, index):
    hit = turn.hits[index]
    text = turn.text
    value = hit.value
    raw = hit.raw
    number = hit.number
    tail = hit.tail
    scale = hit.scale

    previous = turn.hits[index - 1] if index else None
    following = turn.hits[index + 1] if index + 1 < len(turn.hits) else None

    l0 = max(0, hit.begin - 125)
    r0 = min(len(text), hit.stop + 125)
    left_full = text[l0:hit.begin]
    right_full = text[hit.stop:r0]
    left_gap = text[max(l0, previous.stop if previous else 0):hit.begin]
    right_gap = text[hit.stop:min(r0, following.begin if following else len(text))]

    # Локальная область не пересекает соседнее число.
    # Более широкий контекст сохраняет связь через количества и даты.
    left_clause = _BREAK.split(left_gap)[-1]
    right_clause = _BREAK.split(right_gap)[0]
    left = _plain(_CONTRAST.split(left_clause)[-1])
    right = _plain(_CONTRAST.split(right_clause)[0])

    left_msg = left_full.rsplit("\n", 1)[-1]
    right_msg = right_full.split("\n", 1)[0]
    wide_left = _BREAK.split(left_msg)[-1]
    wide_right = _BREAK.split(right_msg)[0]
    wide = _plain(wide_left[-90:] + " " + wide_right[:90])
    bridge = _plain(left_gap[-65:] + " " + right_gap[:65])
    local = _flags(_INTENT, left + " " + right)

    # Отдельная реплика с числом нередко продолжает незавершенную фразу.
    if not left and "\n" in left_gap:
        cross_left = _plain(left_gap.rstrip().rsplit("\n", 1)[-1])
    else:
        cross_left = left
    if not right and "\n" in right_gap:
        cross_right = _plain(right_gap.lstrip().split("\n", 1)[0])
    else:
        cross_right = right

    tail_compact = re.sub(r"[\s.]", "", tail)
    digits = "".join(c for c in raw if c.isdigit())
    word = not digits
    currency = bool(
        _CURRENCY.search(tail)
        or re.match(r"^\s*(?:₽|руб\w*|р\.?)(?!\w)", right_full)
        or (word and _NATIVE_MONEY.search(raw))
    )
    slang = bool(_SLANG(right))
    explicit_scale = bool(scale > 1 or _SCALE.search(tail))
    ambiguous_suffix = tail_compact in ("т", "к", "k", "мл")
    explicit_money = currency or explicit_scale or slang
    strong_money = currency or (
        explicit_scale and not ambiguous_suffix
    ) or bool(re.match(r"^(?:руб|тыс|тыщ|косар|лям|тыр)", right))

    for_price = bool(_FOR(left))
    per = bool(_PER(left))
    limit_to = bool(_TO(left))
    limit_from = bool(_FROM(left))
    in_price = bool(_IN(left))
    conditional = bool(_IF(left))
    bid_l = bool(_BID_LEFT(left))
    bid_r = bool(_BID_RIGHT(right))
    cap_l = bool(_LIMIT_LEFT(left))
    cap_r = bool(_LIMIT_RIGHT(right))
    quote_l = bool(_PRICE_LEFT(left))
    quote_r = bool(_QUOTE_RIGHT(right))
    rate = bool(_RATE_RIGHT(right) or re.match(
        r"^\s*/\s*(?:ч|км|м|шт|сут|час|день|мес|кв|кг)", right_full
    ))
    total = bool(_TOTAL_RIGHT(right) or _TOTAL_LEFT(left))
    delta = bool(_DELTA_LEFT(left) or _DELTA_RIGHT(right))
    delivery_fee = bool(_DELIVERY_LEFT(left) or _DELIVERY_RIGHT(right))
    realty_fee = bool(_REALTY_FEE_LEFT(left) or _REALTY_FEE_RIGHT(right))
    rent_rate = bool(_RENT_RIGHT(right))
    rejected = bool(_REFUSE_LEFT(left) or _REFUSE_RIGHT(right))

    qty_r = bool(_QTY(right) or re.match(r"^\s*(?:%|м[²³]|[²³])", right_full))
    qty_l = bool(_MEASURE_LEFT(left))
    duration = bool(_DURATION(right))
    room = bool(_ROOM(right))
    address = bool(_ADDRESS_LEFT(left))
    date_word = bool(_DATE(right))
    decimal_clock = bool(_CLOCK_RAW.fullmatch(number))
    calendar = bool(_CALENDAR_RAW.fullmatch(number))
    colon_clock = bool(
        _TIME_FORMAT_RIGHT.match(right_full)
        or _TIME_FORMAT_LEFT.search(left_full)
    )
    low = 0 < value <= 31
    small_base = 0 < value / scale <= 31
    time_prep = bool(_TIME_LEFT(left))
    time_strong = bool(_TIME_STRONG_LEFT(left))
    clock = bool(
        not strong_money and (
            colon_clock
            or (decimal_clock and (time_prep or local["scheduling"]))
            or (low and time_strong)
            or (low and time_prep and local["scheduling"])
        )
    )
    date = bool(
        not strong_money and (
            date_word or (calendar and (time_prep or local["scheduling"]))
        )
    )
    dimension = bool(
        _DIM_LEFT.search(left_full) or _DIM_RIGHT.match(right_full)
    )
    range_l = bool(_RANGE_L.search(left_full))
    range_r = bool(_RANGE_R.match(right_full))
    model = bool(_MODEL_LEFT(left) or _MODEL_RIGHT(right))
    id_like = bool(_ID_LEFT.search(left_msg))
    attached = bool(
        _ATTACHED_LEFT.search(left_msg) or _ATTACHED.match(right_msg)
    )
    phone = bool(
        len(digits) >= 10 or (
            not explicit_money and _PHONE_NEAR.search(
                left_msg[-16:] + raw + right_msg[:16]
            )
        )
    )
    year = bool(
        1900 <= value <= 2040 and not strong_money and (
            re.match(r"^(?:г\b|год|года|г в|выпуска)", right)
            or re.search(r"\b(?:год|выпуск|с|от|до|в)$", left)
        )
    )
    tonnage = bool(
        tail_compact == "т" and (
            re.search(r"\b(?:вес|тоннаж|груз|грузоподъемность)\b", left)
            or re.match(r"^(?:груз|тонн|вес|машин|газел)", right)
        )
    )
    room_suffix = bool(
        tail_compact in ("к", "k") and small_base and
        re.match(r"^(?:кв|комн|квартир|студи|на |в )", right)
    )
    nonmoney = bool(
        phone or tonnage or room_suffix or (
            not strong_money and (
                qty_r or duration or room or date or clock or address
                or dimension or model or year or id_like
                or (qty_l and not (for_price or bid_r))
            )
        )
    )

    immediate_q = bool(re.match(r"^[ \t.,₽]*\?", right_msg))
    question = bool(re.search(r"\?", right_msg[:85]))
    question_before = bool(re.search(r"\?\s*$", left_msg))
    bare = bool(
        _BARE.fullmatch(_plain(left_msg))
        and _BARE.fullmatch(_plain(right_msg))
    )
    isolated = bool(not left and not right)
    short_local = len(left) + len(right) <= 16
    cross_bid = bool(
        (not left and _BID_LEFT(cross_left))
        or (not right and _BID_RIGHT(cross_right))
    )
    cross_cap = bool(
        (not left and _LIMIT_LEFT(cross_left))
        or (not right and _LIMIT_RIGHT(cross_right))
    )
    cross_quote = bool(
        (not left and _PRICE_LEFT(cross_left))
        or (not right and _QUOTE_RIGHT(cross_right))
    )

    direct = bid_l or bid_r or cross_bid
    ceiling = cap_l or cap_r or cross_cap
    buyer_action = bool(
        local["pay"] or local["buy"] or local["realty_buy"]
    )
    directed = local["sell_request"] or local["service_request"]
    negotiate = bool(
        direct or ceiling or buyer_action or directed
        or local["agreement"] or local["ceiling"]
    )
    preposition = for_price or per or limit_to or in_price
    possible = bool(
        local["possibility"] and (
            for_price or per or total or explicit_money or value >= 100
        )
    )
    broad_ask = bool(_COST_SEARCH(wide))
    broad_action = bool(_ACTION_SEARCH(wide))
    broad_cap = bool(_CAP_SEARCH(wide))
    bridge_action = bool(_ACTION_SEARCH(bridge))
    bridge_ask = bool(_COST_SEARCH(bridge))
    inquiry = bool(
        local["cost_ask"] or (
            (quote_l or quote_r or local["cost_statement"])
            and (question or local["clarification"])
        )
    )
    quote = bool(
        quote_l or quote_r or cross_quote or local["advertised"]
        or local["external"] or local["clarification"]
    )
    offer_question = bool(
        (question or immediate_q) and (
            directed or direct or local["agreement"] or conditional
            or (for_price and local["possibility"])
        )
    )
    price_question = bool(
        (question or local["cost_ask"]) and (
            inquiry or quote or limit_from
        ) and not (direct or buyer_action or directed or ceiling)
    )
    service_bid = bool(
        local["service_request"] and (
            for_price or per or explicit_money or total
            or value >= 100 or direct
        )
    )
    realty_bid = bool(
        local["realty_buy"] and (
            for_price or limit_to or explicit_money or rent_rate
            or value >= 1000 or local["ceiling"]
        )
    )
    low_limit = bool(limit_from and not (direct or buyer_action))
    upper_limit = bool(limit_to and not (date or clock or duration))
    fake_shape = bool(
        digits and (
            _REPEAT_DIGITS.fullmatch(digits)
            or (len(digits) >= 3 and digits in "01234567890123456789")
        )
    )
    placeholder = bool(
        (fake_shape or value <= 100) and (
            local["advertised"] or quote_l or local["clarification"]
        )
    )
    repeated_token = bool(
        previous and previous.i == hit.i and previous.raw == raw
    )
    is_round = bool(value >= 10 and value % 10 == 0)
    money_like = bool(
        not nonmoney and (
            explicit_money or direct or ceiling or total or rate
            or (value >= 100 and not attached)
            or (value >= 10 and is_round and preposition)
            or (word and local["ceiling"])
        )
    )

    quality = 0
    if value > 0 and not nonmoney:
        quality = 1
        if money_like:
            quality = 2
        if strong_money or total or rate or direct or ceiling:
            quality = 3
        if ambiguous_suffix and not currency and not (direct or total):
            quality = min(quality, 2)
        if delta or delivery_fee or realty_fee:
            quality = min(quality, 1)
        if placeholder:
            quality = min(quality, 1)

    hit.quality = quality
    hit.effective = value

    f = dict(
        word=word,
        currency=currency,
        scale=explicit_scale,
        thousand=scale == 1000,
        million=scale == 1000000,
        weak_suffix=ambiguous_suffix,
        strong_money=strong_money,
        slang=slang,
        fractional=bool(re.search(r"[.,]\d{1,2}(?!\d)", number)),
        grouped=bool(re.search(r"\d[ .,'’]\d{3}(?!\d)", raw)),
        magnitude=math.log10(1.0 + value),
        base_magnitude=math.log10(1.0 + value / scale),
        round10=is_round,
        round50=value >= 50 and value % 50 == 0,
        round500=value >= 500 and value % 500 == 0,
        round1000=value >= 1000 and value % 1000 == 0,
        zeros=min(7, len(digits) - len(digits.rstrip("0"))),
        small_base=small_base,
        fake_shape=fake_shape,
        placeholder=placeholder,
        money_like=money_like,
        quality=quality,
        nonmoney=nonmoney,
        unit_right=qty_r,
        unit_left=qty_l,
        duration=duration,
        room=room or room_suffix,
        address=address,
        clock=clock,
        calendar=date,
        time_prep=time_prep and low,
        clock_form=decimal_clock or colon_clock,
        measure=dimension or tonnage,
        model_number=model or id_like,
        year_context=year,
        contact=phone,
        attached_text=attached,
        range_start=range_r,
        range_end=range_l,
        for_amount=for_price,
        by_amount=per,
        upper=upper_limit,
        lower=low_limit,
        in_amount=in_price,
        conditional=conditional,
        direct_left=bid_l,
        direct_right=bid_r,
        cap_left=cap_l,
        cap_right=cap_r,
        listed_left=quote_l,
        listed_right=quote_r,
        rate=rate,
        total=total,
        delta=delta,
        delivery_fee=delivery_fee,
        realty_fee=realty_fee,
        rent_rate=rent_rate,
        refused_amount=rejected,
        bare=bare,
        isolated=isolated,
        short_local=short_local,
        immediate_question=immediate_q,
        question_after=question,
        question_before=question_before,
        cross_bid=cross_bid,
        cross_cap=cross_cap,
        cross_quote=cross_quote,
        direct=direct,
        ceiling_link=ceiling,
        buyer_action=buyer_action,
        directed=directed,
        negotiate=negotiate,
        possibility_link=possible,
        wide_ask=broad_ask,
        wide_action=broad_action,
        wide_cap=broad_cap,
        bridge_action=bridge_action,
        bridge_ask=bridge_ask,
        inquiry=inquiry,
        quote_context=quote,
        offer_question=offer_question,
        price_question=price_question,
        service_bid=service_bid,
        realty_bid=realty_bid,
        repeated_token=repeated_token,
        local_chars=min(120, len(left) + len(right)),
        gap_left=min(100, len(left_gap)),
        gap_right=min(100, len(right_gap)),
        local_price_offer=bool(money_like and (negotiate or possible)),
        bare_offer=bool(bare and money_like and not quote),
        directed_price=bool(directed and money_like and not inquiry),
        ask_without_offer=bool((inquiry or broad_ask) and not negotiate),
        quote_without_offer=bool(quote and not negotiate),
        ceiling_price=bool((ceiling or local["ceiling"]) and not nonmoney),
        explicit_nonmoney=bool(explicit_money and nonmoney),
        rate_proposal=bool(rate and (negotiate or possible)),
        rate_inquiry=bool(rate and (inquiry or quote)),
        total_proposal=bool(total and (negotiate or possible or for_price)),
        discount_to=bool(local["discount"] and (limit_to or for_price)),
        discount_amount=bool(local["discount"] and delta),
        price_with_delivery=bool(
            local["delivery"] and not delivery_fee and (
                total or direct or buyer_action or for_price
            )
        ),
    )
    for name, flag in local.items():
        f["near_" + name] = flag
    hit.local = f


# Эти три поиска выполняются на более широком участке фразы.
_INTENT_MAP = dict(_INTENT)
_COST_SEARCH = _INTENT_MAP["cost_ask"]
_CAP_SEARCH = _INTENT_MAP["ceiling"]
_ACTION_SEARCH = _word(
    r"готов\w*|дам\b|даю\b|предлагаю|предложу|заплачу|оплачу|"
    r"заберу|забираю|возьму|куплю|беру\b|сниму|давайте|"
    r"отдадите|продадите|сделаете|сможете|возьметесь|"
    r"договоримся|устроит|подойдет|согласны|поедете|"
    r"привезете|отвезете|перевезете|сдадите|уложимся"
)


def _anchor(turn):
    if turn is None:
        return None

    best = None
    best_score = -100
    for hit in turn.hits:
        f = hit.local
        if hit.quality < 1 or hit.value <= 0:
            continue
        score = 3 * hit.quality
        score += 2 * f["strong_money"]
        score += 2 * f["near_cost_statement"]
        score += 2 * f["total"] + f["rate"]
        score += f["bare"] + f["round10"]
        score -= 4 * (f["delta"] or f["delivery_fee"] or f["realty_fee"])
        score -= 3 * f["placeholder"]
        if score >= best_score:
            best = hit
            best_score = score
    return best


def _equivalent(a, b):
    if a <= 0 or b <= 0:
        return False
    return abs(a - b) <= 1e-7 * max(a, b)


def _align(value, reference, allow_scale):
    """Сопоставление разговорных сокращений с полной суммой."""
    if value <= 0 or reference <= 0:
        return value
    ratio = value / reference
    if allow_scale and ratio < 0.01:
        for scale in (1000, 1000000):
            if 0.25 <= ratio * scale <= 2.5:
                return value * scale
    if allow_scale and ratio > 100:
        for scale in (1000, 1000000):
            if 0.25 <= ratio / scale <= 2.5:
                return value / scale
    return value


def _compare(hit, anchor):
    if anchor is None or hit.value <= 0 or anchor.value <= 0:
        return 0.0, False, False, False, False

    x = hit.value
    y = anchor.value
    can_align = bool(
        hit.quality and anchor.quality
        and not hit.local["nonmoney"] and not anchor.local["nonmoney"]
        and not (hit.local["currency"] and anchor.local["currency"])
    )
    adjusted = _align(x, y, can_align)
    ratio = adjusted / y
    same = _equivalent(adjusted, y)
    comparable = 0.2 <= ratio <= 3.0
    return (
        max(-4.0, min(4.0, math.log10(max(ratio, 1e-15)))),
        same,
        bool(comparable and not same and adjusted < y),
        bool(comparable and not same and adjusted > y),
        adjusted != x,
    )


def _echo(hit, turn):
    if turn is None or hit.value <= 0:
        return False, False, False
    exact = False
    scaled = False
    literal = False
    for other in turn.hits:
        if other.value <= 0:
            continue
        if hit.raw == other.raw:
            literal = True
        if _equivalent(hit.value, other.value):
            exact = True
        elif hit.quality and other.quality and not (
            hit.local["currency"] and other.local["currency"]
        ):
            aligned = _align(hit.value, other.value, True)
            if _equivalent(aligned, other.value):
                scaled = True
    return exact, scaled, literal


def _context(turns, t, hit, vertical, earlier_seller, earlier_buyer):
    turn = turns[t]
    prev = turns[t - 1] if t > 0 else None
    reply = turns[t + 1] if t + 1 < len(turns) else None
    prev_buyer = turns[t - 2] if t >= 2 else None
    next_buyer = turns[t + 2] if t + 2 < len(turns) else None

    p = prev.dialog if prev else _EMPTY_DIALOG
    r = reply.dialog if reply else _EMPTY_DIALOG
    pb = prev_buyer.intent if prev_buyer else _EMPTY_INTENT
    nb = next_buyer.intent if next_buyer else _EMPTY_INTENT
    b = turn.intent
    f = hit.local.copy()

    prev_anchor = prev.anchor if prev else None
    reply_anchor = reply.anchor if reply else None
    last_anchor = prev_anchor or earlier_seller
    buyer_anchor = prev_buyer.anchor if prev_buyer else None
    buyer_anchor = buyer_anchor or earlier_buyer

    p_log, p_same, p_lower, p_higher, p_scaled = _compare(hit, last_anchor)
    r_log, r_same, r_lower, r_higher, r_scaled = _compare(hit, reply_anchor)
    b_log, b_same, b_lower, b_higher, b_scaled = _compare(hit, buyer_anchor)

    prev_exact, prev_scaled, prev_literal = _echo(hit, prev)
    reply_exact, reply_scaled, reply_literal = _echo(hit, reply)
    buyer_exact, buyer_scaled, _ = _echo(hit, prev_buyer)

    prev_echo = prev_exact or prev_scaled
    reply_echo = reply_exact or reply_scaled
    buyer_echo = buyer_exact or buyer_scaled
    prev_quote = bool(
        prev_anchor and (
            p["quote"] or prev_anchor.quality >= 2
            or (prev_anchor.local["bare"] and not p["ask_detail"])
        )
    )
    reply_quote = bool(
        reply_anchor and (
            r["quote"] or reply_anchor.quality >= 2
            or (reply_anchor.local["bare"] and not r["ask_detail"])
        )
    )

    reply_plain = reply.plain if reply else ""
    reply_yes = bool(_YES.match(reply_plain))
    reply_no = bool(_NO.match(reply_plain))
    short_no = bool(_SHORT_NO.fullmatch(reply_plain))
    short_yes = bool(reply_yes and len(reply_plain) <= 24)
    reply_review = bool(_REVIEW(reply_plain))
    price_refusal = bool(
        r["refuse_price"] or r["firm"] or (
            reply_no and reply_quote and r_lower
        )
    )
    explicit_response = bool(
        price_refusal or r["accept_bid"] or reply_review
    )
    bid = bool(
        f["direct"] or f["ceiling_link"] or f["buyer_action"]
        or f["directed"] or f["near_agreement"]
    )
    negotiation = bool(
        bid or f["near_ceiling"] or f["possibility_link"]
        or f["conditional"] or f["total_proposal"]
    )
    plausible = bool(
        not f["nonmoney"] and (
            f["money_like"] or (
                hit.value > 0 and (
                    p_lower or p_higher or r_lower or r_higher or p["ask_bid"]
                )
            )
        )
    )

    if (
        last_anchor is not None and hit.quality > 0
        and not f["currency"] and hit.scale == 1
        and last_anchor.value > hit.value
    ):
        hit.effective = _align(hit.value, last_anchor.value, True)
    elif (
        buyer_anchor is not None and hit.quality > 0
        and not f["currency"] and hit.scale == 1
        and buyer_anchor.value > hit.value
    ):
        hit.effective = _align(hit.value, buyer_anchor.value, True)

    request_answer = bool(
        p["ask_bid"] and plausible and not f["near_cost_ask"]
    )
    detail_answer = bool(
        p["ask_detail"] and not p["ask_bid"] and not bid
    )
    counter = bool(
        prev_quote and p_lower and not prev_echo and plausible
    )
    echo_question = bool(
        prev_echo and (
            f["question_after"] or f["near_clarification"]
            or f["inquiry"] or f["listed_right"]
        )
    )
    echo_accept = bool(
        prev_echo and (
            f["buyer_action"] or f["near_agreement"]
            or b["buy"] or b["pay"]
        ) and not f["price_question"]
    )
    reply_counter = bool(
        reply_quote and r_lower and not reply_echo and plausible
    )
    price_answer = bool(
        reply_quote and (f["inquiry"] or f["wide_ask"])
        and not bid and not price_refusal
    )
    seller_confirmation = bool(
        (short_yes or r["confirm"] or r["correction"])
        and (f["inquiry"] or f["quote_context"] or prev_echo)
        and not bid
    )
    past_ask = bool(
        pb["cost_ask"] or pb["cost_statement"] or pb["clarification"]
    )
    past_bid = bool(
        pb["pay"] or pb["buy"] or pb["agreement"]
        or pb["ceiling"] or pb["sell_request"]
        or pb["service_request"] or pb["realty_buy"]
    )
    later_bid = bool(
        nb["pay"] or nb["buy"] or nb["agreement"]
        or nb["ceiling"] or nb["sell_request"]
        or nb["service_request"] or nb["realty_buy"]
    )
    follow_reject = bool(
        nb["expensive"] or nb["external"] or nb["discount"]
    )
    follow_accept = bool(
        nb["agreement"] or nb["buy"] or nb["pay"]
    )
    reject_response = bool(
        plausible and (price_refusal or short_no)
        and not (detail_answer or f["price_question"])
    )
    accept_response = bool(
        plausible and (
            r["accept_bid"] or (short_yes and negotiation)
            or (r["arrange"] and negotiation)
        )
    )
    unprompted = bool(
        plausible and not prev_echo and not f["quote_context"]
        and not f["inquiry"] and not detail_answer
    )
    clean_bid = bool(
        plausible and (negotiation or request_answer)
        and not f["refused_amount"]
        and not f["delta"] and not f["realty_fee"]
        and not f["delivery_fee"] and not f["placeholder"]
    )
    service = vertical == "Services"
    realty = vertical == "Realty"

    f.update(
        turn_index=t,
        turns_before=t,
        turns_after=len(turns) - t - 1,
        buyer_turn=t // 2,
        turn_messages=turn.last - turn.first + 1,
        turn_chars=min(len(turn.text), 1000),
        turn_candidates=len(turn.hits),
        turn_first=turn.first == hit.i,
        turn_last=turn.last == hit.i,
        no_previous_seller=prev is None,
        no_next_seller=reply is None,
        prev_length=min(len(prev.text), 500) if prev else 0,
        reply_length=min(len(reply.text), 500) if reply else 0,
        prev_candidates=len(prev.hits) if prev else 0,
        reply_candidates=len(reply.hits) if reply else 0,
        prev_price_anchor=prev_quote,
        reply_price_anchor=reply_quote,
        seller_history=last_anchor is not None,
        buyer_history=buyer_anchor is not None,
        prev_log_ratio=p_log,
        prev_same_anchor=p_same,
        prev_below=p_lower,
        prev_above=p_higher,
        prev_shorthand=p_scaled,
        prev_exact=prev_exact,
        prev_echo=prev_echo,
        prev_literal=prev_literal,
        reply_log_ratio=r_log,
        reply_same_anchor=r_same,
        below_reply=r_lower,
        above_reply=r_higher,
        reply_shorthand=r_scaled,
        reply_exact=reply_exact,
        reply_echo=reply_echo,
        reply_literal=reply_literal,
        prior_buyer_log_ratio=b_log,
        prior_buyer_same=b_same,
        prior_buyer_lower=b_lower,
        prior_buyer_higher=b_higher,
        prior_buyer_scaled=b_scaled,
        prior_buyer_echo=buyer_echo,
        prev_invitation=p["ask_bid"],
        prev_detail_question=p["ask_detail"],
        prev_firm=p["firm"],
        prev_refusal=p["refuse_price"],
        prev_quotation=p["quote"],
        prev_correction=p["correction"],
        reply_invitation=r["ask_bid"],
        reply_detail_question=r["ask_detail"],
        reply_firm=r["firm"],
        reply_price_refusal=price_refusal,
        reply_bid_accept=r["accept_bid"],
        reply_quotation=r["quote"],
        reply_arrange=r["arrange"],
        reply_correction=r["correction"],
        reply_confirm=r["confirm"],
        reply_review=reply_review,
        reply_yes=reply_yes,
        reply_no=reply_no,
        reply_short_no=short_no,
        reply_short_yes=short_yes,
        reply_explicit=explicit_response,
        answer_bid_request=request_answer,
        answer_detail_request=detail_answer,
        buyer_counter=counter,
        counter_with_intent=bool(counter and negotiation),
        counter_after_ask=bool(counter and past_ask),
        counter_bare=bool(counter and f["bare"]),
        counter_after_rejection=bool(
            plausible and (p["firm"] or p["refuse_price"]) and b_higher
        ),
        seller_counter=reply_counter,
        counter_both_sides=bool(counter and reply_counter),
        seller_answers_cost=price_answer,
        seller_confirms_quote=seller_confirmation,
        echo_question=echo_question,
        echo_accept=echo_accept,
        echo_no_commitment=bool(prev_echo and not bid),
        echo_rejected=bool(prev_echo and f["refused_amount"]),
        echo_reply_reject=bool(reply_echo and price_refusal),
        echo_reply_accept=bool(reply_echo and r["accept_bid"]),
        buyer_first_quote=bool(
            plausible and not prev_echo and not p_same and reply_echo
        ),
        prev_buyer_asked=past_ask,
        prev_buyer_bid=past_bid,
        prev_buyer_expensive=pb["expensive"],
        prev_buyer_discount=pb["discount"],
        prev_buyer_budget=pb["ceiling"],
        next_buyer_bid=later_bid,
        next_buyer_reject=follow_reject,
        next_buyer_accept=follow_accept,
        ask_quote_counter=bool(
            past_ask and prev_quote and plausible and p_lower
        ),
        revised_up=bool(
            past_bid and b_higher and (p["refuse_price"] or p["firm"] or prev_quote)
        ),
        revised_down=bool(
            past_bid and b_lower and plausible and not prev_echo
        ),
        rejection_evidence=reject_response,
        acceptance_evidence=accept_response,
        offer_then_higher=bool(reply_counter and (negotiation or f["bare"])),
        unexplained_quote=bool(
            reply_quote and not negotiation and not price_refusal
            and not request_answer
        ),
        unprompted_amount=unprompted,
        clean_bid=clean_bid,
        strong_bid=bool(
            clean_bid and (
                f["direct"] or f["ceiling_link"] or request_answer
                or counter or reject_response or accept_response
            )
        ),
        bid_without_currency=bool(
            plausible and negotiation and not f["strong_money"]
        ),
        bare_after_quote=bool(f["bare"] and prev_quote),
        bare_after_question=bool(
            f["bare"] and prev and "?" in prev.text
        ),
        bare_rejected=bool(f["bare"] and reject_response),
        bare_seller_counter=bool(f["bare"] and reply_counter),
        question_rejected=bool(f["question_after"] and reject_response),
        service_request_price=bool(
            service and plausible and (
                f["service_bid"] or f["direct"] or f["ceiling_link"]
            )
        ),
        service_budget=bool(
            service and plausible and (
                f["near_ceiling"] or f["wide_cap"] or request_answer
            )
        ),
        service_quote=bool(
            service and (price_answer or seller_confirmation or echo_question)
        ),
        service_quantity=bool(
            service and (
                f["unit_right"] or f["duration"] or f["measure"]
                or f["clock"] or detail_answer
            )
        ),
        service_job_offer=bool(
            service and b["service_job"] and plausible and (
                negotiation or counter or request_answer or reject_response
            )
        ),
        service_task_inquiry=bool(
            service and b["service_job"] and b["cost_ask"]
            and not negotiation and not request_answer
        ),
        service_counter=bool(
            service and counter and not f["inquiry"] and not f["delta"]
        ),
        service_rate_offer=bool(
            service and f["rate"] and (negotiation or request_answer)
        ),
        service_bare_bid=bool(
            service and f["bare"] and plausible
            and (counter or request_answer or reject_response or reply_counter)
        ),
        realty_rent_offer=bool(
            realty and plausible and not f["realty_fee"] and (
                f["realty_bid"] or (
                    f["rent_rate"] and (negotiation or counter)
                )
            )
        ),
        realty_cash_offer=bool(
            realty and plausible and b["cash"] and not f["realty_fee"]
        ),
        realty_budget=bool(
            realty and plausible and (b["ceiling"] or f["upper"])
        ),
        realty_counter=bool(
            realty and counter and not f["realty_fee"]
        ),
        realty_short_price=bool(
            realty and not f["nonmoney"] and 0 < hit.value < 100
            and (p_scaled or r_scaled or f["fractional"] or f["for_amount"])
        ),
        realty_occupancy=bool(
            realty and (
                f["room"] or f["duration"] or f["calendar"]
                or f["unit_right"] or f["address"]
            )
        ),
    )

    for name, flag in b.items():
        f["turn_" + name] = flag

    # Оценка служит для сравнений кандидатов внутри диалога.
    # Она не заменяет обучаемый классификатор и не удаляет кандидатов.
    grade = 0.0
    grade += 0.8 * hit.quality
    grade += 2.5 * f["direct"]
    grade += 2.2 * f["ceiling_link"]
    grade += 1.6 * f["near_pay"]
    grade += 1.3 * f["near_buy"]
    grade += 1.1 * f["directed"]
    grade += 0.9 * f["near_agreement"]
    grade += 0.8 * f["near_ceiling"]
    grade += 0.8 * f["offer_question"]
    grade += 0.8 * f["realty_bid"]
    grade += 0.7 * f["total"]
    grade += 0.5 * f["for_amount"]
    grade += 0.4 * f["possibility_link"]
    grade += 2.2 * request_answer
    grade += 1.7 * counter
    grade += 1.1 * reply_counter
    grade += 1.7 * reject_response
    grade += 1.0 * accept_response
    grade += 0.7 * f["revised_up"]
    grade += 0.6 * (f["bare"] and plausible)
    grade -= 5.0 * f["nonmoney"]
    grade -= 2.6 * f["refused_amount"]
    grade -= 2.2 * f["delta"]
    grade -= 2.2 * f["realty_fee"]
    grade -= 1.8 * f["delivery_fee"]
    grade -= 2.0 * f["placeholder"]
    grade -= 1.8 * f["near_external"]
    grade -= 1.7 * f["near_advertised"]
    grade -= 1.6 * f["price_question"]
    grade -= 1.4 * f["quote_without_offer"]
    grade -= 1.3 * echo_question
    grade -= 1.2 * (prev_echo and not bid)
    grade -= 1.5 * price_answer
    grade -= 1.2 * seller_confirmation
    grade -= 1.2 * detail_answer
    grade -= 0.7 * f["lower"]
    grade -= 0.6 * (f["wide_ask"] and not negotiation)

    hit.features = f
    hit.grade = round(grade, 3)


_EMPTY_INTENT = {name: False for name, _ in _INTENT}
_EMPTY_DIALOG = {name: False for name, _ in _DIALOG}


def _competition(turns):
    buyers = [
        hit for turn in turns if not turn.seller for hit in turn.hits
    ]
    seller_hits = [
        hit for turn in turns if turn.seller for hit in turn.hits
        if hit.value > 0 and hit.quality >= 2
    ]
    if not buyers:
        return

    raw_count = Counter(h.raw for h in buyers)
    value_count = Counter(h.effective for h in buyers if h.effective > 0)
    msg_count = Counter(h.i for h in buyers)
    msg_money = Counter(h.i for h in buyers if h.quality >= 2)
    plausible = [h for h in buyers if h.quality >= 2]
    credible = [
        h for h in buyers
        if h.quality > 0 and h.grade >= 3.0
        and not h.features["refused_amount"]
    ]
    strong = [
        h for h in buyers
        if h.features["clean_bid"] or h.features["answer_bid_request"]
    ]

    best_raw = {}
    raw_min = {}
    raw_max_value = {}
    raw_offer = {}
    for h in buyers:
        best_raw[h.raw] = max(best_raw.get(h.raw, -100.0), h.grade)
        raw_min[h.raw] = min(raw_min.get(h.raw, 100.0), h.grade)
        raw_max_value[h.raw] = max(
            raw_max_value.get(h.raw, 0.0), h.effective
        )
        raw_offer[h.raw] = raw_offer.get(h.raw, False) or h.features["clean_bid"]

    ranking = sorted(best_raw.items(), key=lambda item: -item[1])
    best_grade = ranking[0][1]
    second_grade = ranking[1][1] if len(ranking) > 1 else best_grade
    max_price = max((h.effective for h in plausible), default=0.0)
    max_credible = max((h.effective for h in credible), default=0.0)
    max_strong = max((h.effective for h in strong), default=0.0)
    best_credible_grade = max((h.grade for h in credible), default=0.0)

    # Сводка всех предыдущих цен продавца нужна при длинных диалогах.
    seller_first = {}
    seller_last = {}
    for h in seller_hits:
        seller_first.setdefault(h.value, h.i)
        seller_last[h.value] = h.i

    earlier_top = {}
    later_top = {}
    top = -20.0
    top_value = 0.0
    for h in buyers:
        earlier_top[id(h)] = (top, top_value)
        top = max(top, h.grade)
        if h.grade >= 3 and h.quality:
            top_value = max(top_value, h.effective)
    top = -20.0
    top_value = 0.0
    for h in reversed(buyers):
        later_top[id(h)] = (top, top_value)
        top = max(top, h.grade)
        if h.grade >= 3 and h.quality:
            top_value = max(top_value, h.effective)

    global_index = {id(h): j for j, h in enumerate(buyers)}
    first_money = plausible[0] if plausible else None
    last_money = plausible[-1] if plausible else None

    for turn in turns:
        if turn.seller:
            continue

        turn_money = [h for h in turn.hits if h.quality >= 2]
        turn_max = max((h.effective for h in turn_money), default=0.0)
        turn_grade = max((h.grade for h in turn.hits), default=0.0)
        turn_has_quantity = any(h.local["nonmoney"] for h in turn.hits)
        turn_has_quote = any(h.local["quote_context"] for h in turn.hits)
        turn_has_bid = any(h.features["clean_bid"] for h in turn.hits)

        for j, h in enumerate(turn.hits):
            f = h.features
            index = global_index[id(h)]
            v = h.effective
            prev = turn.hits[j - 1] if j else None
            nxt = turn.hits[j + 1] if j + 1 < len(turn.hits) else None
            prev_same = bool(prev and prev.i == h.i)
            next_same = bool(nxt and nxt.i == h.i)
            prev_qty = bool(prev and prev.local["nonmoney"])
            next_qty = bool(nxt and nxt.local["nonmoney"])
            prev_money = bool(prev and prev.quality >= 2)
            next_money = bool(nxt and nxt.quality >= 2)
            prev_offer = bool(prev and prev.features["clean_bid"])
            next_offer = bool(nxt and nxt.features["clean_bid"])
            prev_quoted = bool(prev and prev.local["quote_context"])
            next_quoted = bool(nxt and nxt.local["quote_context"])

            before_grade, before_value = earlier_top[id(h)]
            after_grade, after_value = later_top[id(h)]
            raw_grade = best_raw[h.raw]
            competitor = (
                second_grade if ranking[0][0] == h.raw else best_grade
            )
            previous_seller = seller_first.get(h.value, h.i) < h.i
            later_seller = seller_last.get(h.value, h.i) > h.i
            raw_value = raw_max_value[h.raw]
            earlier_higher = bool(before_value > v > 0)
            later_higher = bool(after_value > v > 0)

            f.update(
                grade=h.grade,
                best_same_text=raw_grade,
                same_text_gain=round(raw_grade - h.grade, 3),
                same_text_spread=round(raw_grade - raw_min[h.raw], 3),
                same_text_offer=raw_offer[h.raw],
                raw_occurrences=raw_count[h.raw],
                amount_occurrences=value_count.get(v, 0),
                distinct_texts=len(best_raw),
                distinct_amounts=len(value_count),
                buyer_money_count=len(plausible),
                credible_count=len(credible),
                strong_count=len(strong),
                message_candidates=msg_count[h.i],
                message_money_count=msg_money[h.i],
                price_only_in_message=bool(
                    h.quality >= 2 and msg_money[h.i] == 1
                ),
                turn_money_count=len(turn_money),
                turn_has_quantity=turn_has_quantity,
                turn_has_quote=turn_has_quote,
                turn_has_bid=turn_has_bid,
                turn_only_money=bool(h.quality >= 2 and len(turn_money) == 1),
                turn_price_with_quantity=bool(
                    h.quality >= 2 and turn_has_quantity
                ),
                turn_best=h.grade == turn_grade,
                turn_gap=round(h.grade - turn_grade, 3),
                turn_high_money=bool(turn_max > 0 and v == turn_max),
                turn_rank=j,
                turn_remaining=len(turn.hits) - j - 1,
                candidate_fraction=index / max(1, len(buyers) - 1),
                previous_same_message=prev_same,
                next_same_message=next_same,
                previous_quantity=prev_qty,
                next_quantity=next_qty,
                previous_money=prev_money,
                next_money=next_money,
                previous_offer=prev_offer,
                next_offer=next_offer,
                previous_quoted=prev_quoted,
                next_quoted=next_quoted,
                quantity_then_price=bool(
                    prev_qty and h.quality >= 2 and not f["nonmoney"]
                ),
                price_then_quantity=bool(
                    next_qty and h.quality >= 2 and not f["nonmoney"]
                ),
                quote_then_bid=bool(
                    prev_quoted and f["clean_bid"]
                    and prev and prev.effective > v
                ),
                bid_then_quote=bool(
                    next_quoted and f["clean_bid"]
                    and nxt and nxt.effective > v
                ),
                range_upper_price=bool(
                    f["range_end"] and prev and v > prev.effective
                    and not f["nonmoney"]
                ),
                range_lower_price=bool(
                    f["range_start"] and nxt and v < nxt.effective
                    and not f["nonmoney"]
                ),
                adjacent_higher=bool(
                    (prev_money and prev.effective > v)
                    or (next_money and nxt.effective > v)
                ),
                adjacent_lower=bool(
                    (prev_money and prev.effective < v)
                    or (next_money and nxt.effective < v)
                ),
                adjacent_stronger=bool(
                    (prev and prev.grade > h.grade)
                    or (nxt and nxt.grade > h.grade)
                ),
                first_money=h is first_money,
                last_money=h is last_money,
                top_money=bool(max_price > 0 and v == max_price),
                relative_money=min(5.0, v / max(1.0, max_price)),
                top_credible=bool(max_credible > 0 and v == max_credible),
                top_strong=bool(max_strong > 0 and v == max_strong),
                lower_than_credible=bool(0 < v < max_credible),
                higher_than_credible=bool(v > max_credible > 0),
                relative_credible=(
                    min(5.0, v / max_credible) if max_credible > 0 else 0.0
                ),
                best_grade=raw_grade == best_grade,
                best_occurrence=h.grade == best_grade,
                grade_gap=round(h.grade - best_grade, 3),
                raw_margin=round(raw_grade - competitor, 3),
                credible_gap=round(h.grade - best_credible_grade, 3),
                only_distinct=len(best_raw) == 1,
                only_credible=bool(
                    len(credible) == 1 and credible[0] is h
                ),
                only_strong=bool(
                    len(strong) == 1 and strong[0] is h
                ),
                raw_max_credible=bool(
                    max_credible > 0 and raw_value == max_credible
                ),
                earlier_stronger=before_grade > h.grade,
                later_stronger=after_grade > h.grade,
                earlier_credible=before_value > 0,
                later_credible=after_value > 0,
                earlier_higher=earlier_higher,
                later_higher=later_higher,
                raised_offer=bool(
                    before_value > 0 and v > before_value and h.grade >= 3
                ),
                superseded_offer=bool(
                    later_higher and h.grade >= 3
                ),
                previous_seller_amount=previous_seller,
                later_seller_amount=later_seller,
                seller_first_amount=bool(
                    previous_seller and not f["prior_buyer_echo"]
                ),
                seller_repeats_new=bool(
                    later_seller and not previous_seller and h.quality >= 2
                ),
            )


@lru_cache(maxsize=4)
def _analyze(rows, vertical, forced=None):
    turns = _turns(rows, forced)

    for turn in turns:
        for j in range(len(turn.hits)):
            _local(turn, j)
        turn.anchor = _anchor(turn)

    earlier_seller = None
    earlier_buyer = None
    for t, turn in enumerate(turns):
        if turn.seller:
            if turn.anchor is not None and turn.anchor.quality >= 2:
                earlier_seller = turn.anchor
            continue

        for hit in turn.hits:
            _context(
                turns, t, hit, vertical, earlier_seller, earlier_buyer
            )
        if turn.anchor is not None and turn.anchor.quality >= 2:
            earlier_buyer = turn.anchor

    _competition(turns)

    result = {}
    for turn in turns:
        if turn.seller:
            continue
        for hit in turn.hits:
            result[(hit.i, hit.start, hit.end)] = {
                "ex_" + key: value
                for key, value in hit.features.items()
            }
    return result


def expert(messages, i, start, end, vertical) -> dict:
    """Возвращает числовые и логические признаки одного кандидата.

    start и end задаются в исходном тексте messages[i]["text"].
    Учитываются реплики обеих сторон до и после кандидата.
    """
    rows = tuple(
        (bool(message.get("side")), message.get("text") or "")
        for message in messages
    )
    key = (i, start, end)
    result = _analyze(rows, vertical).get(key)

    if result is None:
        # Дополнительные словесные варианты из pattern(train) могут
        # отсутствовать в базовом регулярном выражении.
        result = _analyze(rows, vertical, key)[key]

    return result.copy()