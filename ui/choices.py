"""Показ последней подборки в чате. Источник данных — результат локального подбора."""

import re
from dataclasses import dataclass

from travel_agent.agent.options import Option
from travel_agent.agent.rules import _hotel_label

NOTICE = ("Цены ориентировочные. Обратный перелёт отдельно не рассчитывается. "
          "Стоимость проживания и пакета для всей группы не подтверждена.")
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


def _why(option: Option, budget: int) -> str:
    if option.tour_id:
        return "перелёт и отель в одном предложении"
    if option.label == "Экономный":
        return "минимальная стоимость среди сочетаний перелёта и отеля"
    if option.label == "Лучшее под бюджет":
        return (f"отель {option.hotel['stars']}★ с рейтингом {option.hotel['rating']}, "
                f"запас по расчёту {budget - option.total} ₽")
    return "подходит под заданные условия"


def _card(i: int, option: Option, budget: int, *, details: bool = False) -> str:
    o = option
    name = _hotel_label(o.hotel)
    lines = [f"**{i}. {o.label} — {o.total} ₽** · «{name}» {o.hotel['stars']}★"]
    if o.tour_id:
        lines.append(f"{o.flight['airline']} · стоимость пакета по каталогу")
        if o.tour_note:
            lines.append(o.tour_note)
    else:
        lines.append(f"Перелёт {o.flight['airline']} {o.flight_total} ₽ + отель {o.hotel_total} ₽")
    lines.append(", ".join(tag for tag in o.features if tag not in {"отмена", "всё включено в пакет"}))
    if details:
        flight, hotel = o.flight, o.hotel
        lines.append(f"Рейс {flight['departure_time']}–{flight['arrival_time']}. Рейтинг отеля {hotel['rating']}.")
        lines.append("Багаж включён." if flight.get("baggage_included") else "В тарифе только ручная кладь.")
        lines.append("Завтрак включён." if hotel.get("breakfast_included") else "Завтрак не указан как включённый.")
        lines.append("Для отеля указана бесплатная отмена." if hotel.get("free_cancellation")
                     else "Бесплатная отмена отеля не подтверждена.")
        lines.append("Условия отмены билета и тура нужно проверять отдельно.")
    lines.append("_Почему подходит_ — " + _why(o, budget))
    return "  \n".join(lines)


@dataclass(frozen=True)
class Selection:
    options: tuple[Option, ...]
    budget: int
    body: str

    @classmethod
    def create(cls, options, hints, budget, summary):
        if not options:
            body = ("Под эти условия варианта нет. Можно поднять бюджет, сократить число ночей "
                    "или смягчить требования.")
        else:
            body = "\n\n".join(_card(i, o, budget) for i, o in enumerate(options, 1))
            if hints and not min(options, key=lambda o: o.total).tour_id:
                body += "\n\nМожно " + ", ".join(hints) + "."
            body += "\n\n" + NOTICE
        return cls(tuple(options), budget, f"_{summary}_\n\n{body}")

    def details(self, numbers):
        if any(n < 1 or n > len(self.options) for n in numbers):
            return f"В текущей подборке вариантов — {len(self.options)}. Список можно открыть через /options."
        cards = [_card(n, self.options[n - 1], self.budget, details=True) for n in numbers]
        return "\n\n".join([*cards, NOTICE])
