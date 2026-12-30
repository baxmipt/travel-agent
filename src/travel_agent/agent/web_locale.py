import re


CITY_EN = {"RGK": "Altai", "AER": "Sochi", "KZN": "Kazan", "KGD": "Kaliningrad", "IST": "Istanbul",
           "DXB": "Dubai", "BKK": "Bangkok", "AYT": "Antalya", "BCN": "Barcelona", "HKT": "Phuket"}
MONTHS_EN = "january february march april may june july august september october november december".split()
MONTH = "|".join(MONTHS_EN)


def reply_language(text: str, current: str | None) -> str:
    if text.lstrip().startswith('/'):
        _,_,argument = text.partition(' ')
        if not re.search(r'[A-Za-zА-Яа-яЁё]',argument):
            return current or 'ru'
        text = argument
    if re.search(r"\b(?:in english|on english|на английском|по-английски)\b", text, re.I):
        return "en"
    if re.search(r"\b(?:по-русски|на русском|in russian)\b", text, re.I):
        return "ru"
    if current:
        return current
    latin = len(re.findall(r"[a-z]", text, re.I))
    cyrillic = len(re.findall(r"[а-яё]", text, re.I))
    return "en" if latin >= 3 and latin > cyrillic else "ru"


def normalized_english(text: str) -> str:
    adults_only = not re.search(r"\b(?:child(?:ren)?|kids?|infant|baby)\b", text, re.I)
    def dates(match):
        first, day, second, end, year = match.groups()
        month = MONTHS_EN.index(first.casefold()) + 1
        end_month = MONTHS_EN.index(second.casefold()) + 1 if second else month
        return f"с {year}-{month:02d}-{int(day):02d} по {year}-{end_month:02d}-{int(end):02d}"

    text = re.sub(rf"\b({MONTH})\s+(\d{{1,2}})\s*(?:to|through|[-–—])\s*(?:({MONTH})\s+)?"
                  r"(\d{1,2}),?\s+(\d{4})\b", dates, text, flags=re.I)
    text = re.sub(rf"\b({MONTH})\s+(\d{{1,2}}),?\s+(\d{{4}}),?\s+(?:and\s+)?(?:returning|to|check-out)\s+"
                  rf"({MONTH})\s+(\d{{1,2}})(?:,?\s+\d{{4}})?\b",
                  lambda m: f"с {m[3]}-{MONTHS_EN.index(m[1].casefold()) + 1:02d}-{int(m[2]):02d} "
                            f"по {m[3]}-{MONTHS_EN.index(m[4].casefold()) + 1:02d}-{int(m[5]):02d}", text, flags=re.I)
    translations = (
        (r"\b(?:from|check[- ]in)\s+(?=\d{4}-\d{2}-\d{2}\b)", "с "),
        (r"\bfrom\s+(?:saint|st\.?)[ -]+petersburg\b", "из Санкт-Петербурга"),
        (r"\bfrom\s+moscow\b", "из Москвы"),
        (r"\b(?:no flights?|without flights?|hotel only|only need a hotel)\b", "только отель"),
        (r"\b(?:by train|travell?ing by train)\b", "поездом"),
        (r"\bround[- ]trip(?: flights?)?\b", "перелёт туда и обратно"),
        (r"\b(?:no|without) (?:checked )?(?:baggage|bags?|luggage)\b|\b(?:hand luggage|carry[- ]on) only\b", "только ручная кладь, багаж не нужен"),
        (r"\b(?:checked (?:baggage|bags?)|checked-in luggage)\b", "багаж нужен"),
        (r"\bpassport might not be valid for entry\b", "загранпаспорт может не подойти для въезда"),
        (r"\bno (?:children|kids)\b", "детей нет"),
        (r"\btwo adults\b", "двое взрослых, детей нет" if adults_only else "двое взрослых"),
        (r"\bone adult\b", "1 взрослый, детей нет" if adults_only else "1 взрослый"),
        (r"\b(?:with|including)\s+(?:(?:a|one|\d+)\s+)?(?:child(?:ren)?|kids?|an infant|a baby)\b", "с ребёнком"),
        (r"\bsochi\b", "Сочи"), (r"\bkazan\b", "Казань"), (r"\bdubai\b", "Дубай"),
        (r"\bistanbul\b", "Стамбул"), (r"\bbarcelona\b", "Барселона"),
        (r"\b(?:budget|maximum)\b", "бюджет"),
        (r"\b(?:for (?:a|one) week|for seven nights)\b", "на неделю"),
        (r"\bwith (?:a )?(?:swimming )?pool\b", "с бассейном"),
        (r"\bbreakfast\b", "завтрак"),
        (r"\b(?:cheapest listed hotel|cheapest hotel)\b", "самый дешёвый отель"),
    )
    for pattern, replacement in translations:
        text = re.sub(pattern, replacement, text, flags=re.I)
    text = re.sub(r"\b(\d{1,3}(?:,\d{3})+)\b", lambda m: m[1].replace(",", ""), text)
    text = re.sub(r"\bRUB\s*(\d+)\b", r"бюджет \1 рублей", text, flags=re.I)
    text = re.sub(r"\b(\d+)\s*(?:rubles|roubles|RUB)\b", r"бюджет \1 рублей", text, flags=re.I)
    text = re.sub(r"\b(\d+)\s*(?:british pounds|pounds|GBP)\b", r"бюджет \1 GBP", text, flags=re.I)
    return text


def english_status(text: str) -> str | None:
    if match := re.search(r"Дата (\d{4}-\d{2}-\d{2}) уже прошла", text):
        prefix = "Sorry, I misunderstood. " if "не так понял" in text else ""
        return f"{prefix}The date {match[1]} has already passed. Please give a future departure date."
    if "ручная проверка документов" in text:
        budget = re.search(r"новый бюджет (\d+) ₽", text)
        detail = f"I've recorded the new budget of {budget[1]} RUB. " if budget else ""
        return detail + "The travel documents need manual review. Trip planning is paused."
    if match := re.search(r"В бюджете (\d+) ₽ варианта нет\. Минимально возможная цена под ваши условия — (\d+) ₽", text):
        detail = f"No options within {match[1]} RUB. The lowest catalog total for these conditions is {match[2]} RUB."
        return detail + (" Would you like to raise the budget?" if "Поднять бюджет" in text else "")
    replies = (
        ("По этому направлению", "This destination isn't in the travel catalog. Which destination would you like instead?"),
        ("Куда хотите поехать", "Where would you like to go? I can suggest a destination if you share your dates and budget."),
        ("Из какого города вылет", "Where will you depart from? I have flights from Moscow and Saint Petersburg."),
        ("Нужен билет туда-обратно", "Do you need a round trip, a one-way flight, or just a hotel?"),
        ("На сколько ночей", "How many nights are you planning to stay?"),
        ("С какого числа", "What is the start date of your trip?"),
        ("Сколько человек поедет", "How many people are travelling?"),
        ("С вами едет ребёнок", "Are any children travelling with you?"),
        ("Какой бюджет", "What is your total budget in rubles?"),
        ("Багаж нужен", "Do you need checked baggage, or is hand luggage enough?"),
        ("Цены у меня в рублях", "The catalog is priced in Russian rubles. What is your budget in rubles?"),
        ("Такой даты в календаре нет", "That calendar date doesn't exist. Please give valid check-in and check-out dates."),
        ("Дата выезда должна быть позже", "Check-out must be after check-in. Please confirm the dates."),
        ("Не разобрал фразу", "I couldn't understand that. Could you rephrase it?"),
    )
    return next((english for russian, english in replies if russian in text), None)


def readable_reply(content: object) -> str | None:
    if not isinstance(content, str):
        return None
    text = content.strip()
    label = text.strip("`*_# .:!\"'").casefold()
    if not label or label in {"info", "plan", "replan", "clarify", "chat", "local_scope", "none", "null", "unknown"}:
        return None
    return text if not re.match(r"^```|^\{|^\[\s*[\"{\[]", text) else None
