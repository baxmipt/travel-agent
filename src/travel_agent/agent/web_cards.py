import re

from travel_agent.agent.rules import _hotel_label

ORDINAL = re.compile(r"\b(перв|втор|трет)(?:ый|ой|ого|ому|ом|ым|ий|ьего|ьему|ьем|ьим|ая|ую|ья|ью|ое|ье)\b")
NUMBER = re.compile(r"(?:\bвариант\w*\s*(?:номер\s*|№\s*)?|№\s*|(?<!\w)(?=\d+(?:-?[а-я]+)?\s+вариант))"
                    r"(\d{1,3})(?!\d)")
REFERENCE = re.compile(r"\b(?:вариант\w*|предложени\w*|из них|сравни\w*|подробнее|"
                       r"расскажи\w*|покажи\w*|багаж\w*|завтрак\w*|отел\w*|стоит|цена|цене|рейс\w*)\b")


def option_numbers(text: str, *, shown: bool) -> list[int]:
    """Распознаём ссылки на показанные варианты, не забирая числа из анкеты."""
    if re.search(r"\b(?:ночей|ночи|ночь|гостей|человек|рублей|тысяч|руб)\b", text):
        return []
    if re.search(r"\b(?:измени\w*|добав\w*|убери|увелич\w*|уменьш\w*|оформ\w*|"
                 r"забронир\w*|оплат\w*|проверк\w*|правил\w*|отменить|купить)\b", text):
        return []
    if re.fullmatch(r"/options \d{1,3}|(?:вариант )?№\s*\d{1,3}", text):
        return [int(re.search(r"\d+", text)[0])]
    if shown and re.fullmatch(r"\d{1,2}", text):
        return [int(text)]
    result = [int(m[1]) for m in NUMBER.finditer(text)]
    if not result and not (shown or re.search(r"\bвариант\w*\b", text)):
        return []
    if not result and not (REFERENCE.search(text) or "отмен" in text or re.fullmatch(
            r"(?:(?:а|и|про|во?|по|давай|из|на) )*(?:перв|втор|трет)\w*", text)):
        return []
    if re.search(r"\b(?:перв|втор|трет)\w* (?:день|ночь|ребен\w*|пассажир\w*|раз|город\w*)\b", text):
        return []
    result.extend({"перв": 1, "втор": 2, "трет": 3}[m[1]] for m in ORDINAL.finditer(text))
    if shown and re.match(r"сравни\w*\b", text):
        result.extend(map(int, re.findall(r"\b\d{1,2}\b", text)))
    return list(dict.fromkeys(result))


def fingerprint(req, options):
    import json
    return json.dumps([req, [(o.hotel.get("hotel_id"), (o.flight or {}).get("flight_id"), o.tour_id, o.total)
                             for o in options]], sort_keys=True, ensure_ascii=False)


def card_details(options, numbers, package_comparison, language="ru"):
    if not options:
        return "Подборки пока нет. Сначала подберём поездку."
    if any(n < 1 or n > len(options) for n in numbers):
        return f"В текущей подборке {len(options)} вариантов. Укажите номер из неё."
    cards = []
    for n in numbers:
        o = options[n - 1]
        h, f = o.hotel, o.flight
        if language == "en":
            lines = [f"**{n}. Option — {o.total} RUB total** · {_hotel_label(h)} {h['stars']}*"]
            if o.tour_id:
                lines.append("The catalog provides a single package price, without a component breakdown. "
                             f"Separate purchase price: {o.flight_total + o.hotel_total} RUB.")
            else:
                lines.append(f"Flight {o.flight_total} RUB + hotel {o.hotel_total} RUB." if f else f"Hotel {o.hotel_total} RUB.")
            if f:
                lines.append(f"{f['airline']}: {f['departure_time']} to {f['arrival_time']}. "
                             + ("Checked baggage included." if f.get("baggage_included") else "Carry-on only."))
            lines.extend([f"Hotel rating: {h.get('rating', 'unknown')}.",
                          "Breakfast included." if h.get("breakfast_included") else "Breakfast not included.",
                          "The hotel is marked as offering free cancellation." if h.get("free_cancellation")
                          else "Free hotel cancellation is not confirmed.",
                          "The catalog does not specify cancellation deadlines or penalties. Flight and package cancellation "
                          "terms require a separate check with the supplier. Hotel cancellation does not guarantee a full trip refund."])
            cards.append("\n\n".join(lines))
            continue
        lines = [f"**{n}. {o.label} — {o.total} ₽ за всех** · «{_hotel_label(h)}» {h['stars']}*"]
        if o.tour_id:
            lines.append(package_comparison(o))
        else:
            lines.append(f"Перелёт {o.flight_total} ₽ + отель {o.hotel_total} ₽." if f else f"Отель {o.hotel_total} ₽.")
        if f:
            lines.append(f"{f['airline']}: {f['departure_time']} → {f['arrival_time']}. "
                         + ("Багаж включён." if f.get("baggage_included") else "Только ручная кладь."))
        lines.append(f"Рейтинг отеля: {h.get('rating', 'не указан')}.")
        lines.append("Завтрак включён." if h.get("breakfast_included") else "Завтрак не включён.")
        lines.append("Для отеля указана бесплатная отмена." if h.get("free_cancellation")
                     else "Бесплатная отмена отеля не подтверждена.")
        lines.append("Срок бесплатной отмены и размер возможного штрафа в каталоге не указаны. "
                     "Условия отмены билета и пакетного тура нужно проверять отдельно у поставщика. "
                     "Отмена отеля не означает возврат всей стоимости поездки.")
        cards.append("\n\n".join(lines))
    return "\n\n".join(cards)


def referenced_cards(text, *, shown):
    normalized = text.casefold().replace("ё", "е")
    if re.search(r"\b(?:change|increase|reduce|raise|lower|add|remove|book|pay|switch|instead)\b", normalized):
        return []
    english = {"first": "первый", "second": "второй", "third": "третий", "option": "вариант",
               "details": "подробнее", "compare": "сравни", "cancellation": "отмена"}
    for word, value in english.items():
        normalized = re.sub(rf"\b{word}\b", value, normalized)
    return option_numbers(normalized, shown=shown)

