import re


HELP = """**Подбор и справка**

Можно писать своими словами или пользоваться кнопками.

- /continue — продолжить с сохранённой заявкой.
- /options — показать подборку; /options 1 — подробности первого варианта.
- /status — посмотреть заявку.
- /rules — документы; /rules и вопрос — справка по правилам.
- /undo — отменить последнюю правку заявки.
- /reset — начать новую заявку.
- /help — показать команды.

Бронирование и оплату я не выполняю. Цены и наличие на даты нужно подтвердить у поставщика."""


def navigation(text):
    q = " ".join(text.casefold().replace("ё", "е").split()).rstrip(" .!?")
    if q in {"/help", "помощь", "команды", "покажи команды", "как пользоваться чатом"}:
        return "/help"
    if q == "/status" or re.fullmatch(r"(?:покажи |напомни |какая )?(?:моя |мою |текущая |текущую )?(?:заявка|заявку|параметры(?: поездки)?)", q):
        return "/status"
    if q in {"/options", "/continue"} or re.fullmatch(
        r"(?:(?:а|ну|и|так|ладно|давай|вернись|вернемся|обратно|назад|к|покажи|все|мои|что|там|в) )*"
        r"(?:варианты|подборке|подбору|подборку|подбор|итоге|дальше|продолжим(?: подбор)?|продолжай)", q
    ):
        return "/continue"
    if q == "/reset" or re.fullmatch(r"(?:начни|начнем|давай|начать) (?:все )?(?:заново|сначала)|сбрось заявку", q):
        return "/reset"
    if q == "/undo" or re.fullmatch(r"(?:отмени|откати|верни) (?:последн\w+ |предыдущ\w+ )?(?:правку|изменение|параметры|заявку)", q):
        return "/undo"
    return None


def budget_reply(text):
    q = text.strip().casefold()
    if re.search(r"\b(?:если|if|provided)\b", q):
        return None, ""
    if re.search(r'\bне (?:поднима\w*|повыша\w*|увеличива\w*|устанавлива\w*)',q):
        return False, ''
    match = re.match(
        r"^(?P<yes>да(?:вай)?|согласен|согласна|подтверждаю|установить|поднять|повысить|подними(?: бюджет)?|повышай|yes|go ahead)"
        r"(?:\s*[, ]\s*(?:поднять|установить|повысить|подними|точно))?\b(?P<rest>.*)$", q
    )
    if match:
        rest = match['rest'].strip(' ,.!')
        if not rest or re.match(r"(?:а|и|но)\b", rest):
            return True, rest
    if re.fullmatch(r"(?:нет(?: смысла)?|не (?:надо|нужно|устанавливать|установить|поднимай|повышай)|оставь как есть|no)[.!\s]*", q):
        return False, ""
    return None, ""


def buttons(req, options, pending, fields, offer):
    choices = []
    if offer:
        choices.extend([(offer['label'], '/apply'), ('Оставить фильтр как есть', '/decline-filter')])
    if pending and pending[0] == 'raise':
        choices.extend([(f'Установить {pending[1]} ₽', '/budget yes'), ('Оставить бюджет', '/budget no')])
    elif pending and pending[0] == 'confirm_budget':
        choices.append(('Да, сумма верная', 'да, точно'))
    elif pending and pending[0] == 'switch_origin':
        choices.extend((city, city) for city in pending[1])
        choices.append(('Оставить вылет', 'нет'))
    elif set(fields or ()) == {'baggage_required'}:
        choices.extend([('С багажом', 'багаж нужен'), ('Ручная кладь', 'без багажа')])
    elif set(fields or ()) == {'with_child'}:
        choices.extend([('С ребёнком', 'с ребёнком'), ('Без детей', 'без детей')])
    elif set(fields or ()) == {'round_trip', 'flight_needed'}:
        choices.extend([('Туда и обратно', 'туда-обратно'), ('В одну сторону','только туда'), ('Только отель', 'только отель')])
    if options and not pending and not fields:
        choices.extend((f'Вариант {i}', f'/options {i}') for i in range(1, len(options)+1))
    choices.extend([('Продолжить подбор', '/continue'), ('Моя заявка', '/status'), ('Правила', '/rules'), ('Помощь', '/help')])
    return choices


FILTERS = (
    ('free_cancellation', r'отмен|аннулир|возврат', r'бесплатн\w* отмен|отмен\w* (?:бесплатн|без штраф)', 'отели с бесплатной отменой', 'С бесплатной отменой отеля'),
    ('baggage_required', r'багаж|чемодан|ручн\w* клад', r'предпоч\w*[^.!?]{0,40}с багажом|багаж (?:обязател|включ)', 'тарифы с багажом', 'С багажом'),
    ('direct_only', r'прям\w* (?:рейс|перелет)|пересад|стыков', r'прям\w* (?:рейс|перелет)|без пересад', 'прямые рейсы', 'Без пересадок'),
    ('breakfast', r'завтрак|питани', r'завтрак', 'отели с завтраком', 'С завтраком'),
    ('family_room', r'семейн\w* номер|размещени\w* (?:с )?ребен|family room', r'семейн\w* номер|family room', 'отели с семейным номером', 'Семейный номер'),
    ('beach', r'пляж|у моря|побереж', r'пляж|у моря', 'отели у пляжа', 'У пляжа'),
)


def policy_offer(question, answer, req):
    from travel_agent.agent.trip_request import AMENITY_FIELDS
    q = question.casefold().replace('ё', 'е')
    if not answer.rule_refs:
        return None
    for field, topic, evidence, description, label in FILTERS:
        if not re.search(topic, q) or req.get(field) or req.get('amenities', {}).get(AMENITY_FIELDS.get(field, field)):
            continue
        if field == 'free_cancellation' and re.search(r'билет|рейс|перелет|тариф|\bтур\w*|пакет', q):
            continue
        if re.search(evidence, answer.decision_rationale.casefold().replace('ё', 'е')):
            return {'delta': {field: True}, 'description': description, 'label': label}
    return None


def english_overview(text):
    match = re.fullmatch(r'(?:please )?(?:what are|show(?: me)?|explain|tell me about) (?:all |the |your )*(cancellation|booking) (?:conditions|terms|restrictions|rules)[?.!\s]*',text.strip(),re.I)
    return 'Покажи условия ' + ('отмены' if match[1].casefold()=='cancellation' else 'бронирования') if match else None


def english_summary(req):
    from travel_agent.agent.web_locale import CITY_EN
    parts = [CITY_EN[req['destination']]] if req.get('destination') in CITY_EN else []
    parts += [f'{label}: {req[key]}' for key,label in [('origin_city','departure'),('start_date','start'),('end_date','end'),('nights','nights'),('travelers_count','travellers'),('rooms_count','rooms'),('budget_rub','total budget RUB')] if key in req]
    parts += [yes if req[key] else no for key,yes,no in [('with_child','with a child','no children'),('baggage_required','checked baggage required','carry-on only'),('round_trip','round trip','one way'),('flight_needed','flight needed','hotel only')] if key in req]
    labels = {'free_cancellation_required':'free hotel cancellation','breakfast_required':'breakfast','family_room_required':'family room','direct_only':'direct flights','beach_required':'beach','pool_required':'pool'}
    parts += [label for key,label in labels.items() if req.get('amenities',{}).get(key)]
    return 'Your request: ' + ', '.join(parts) + '.' if parts else 'Trip parameters have not been set yet.'
