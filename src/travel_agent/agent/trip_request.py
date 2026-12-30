"""Извлечение заявки на поездку из свободной речи через модель.

Регулярки не понимают живой язык («дней на 5», «неважно откуда», «тысяч 150»),
поэтому поля из реплики извлекает LLM со структурированным выводом. Накопленная
заявка хранится в UI между репликами; эта модель лишь обновляет её по новой фразе.
"""

import re
from datetime import date, timedelta
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from travel_agent.agent.web_locale import CITY_EN

DESTINATIONS = {
    "RGK": "Горный Алтай", "AER": "Сочи", "KZN": "Казань", "KGD": "Калининград",
    "IST": "Стамбул", "DXB": "Дубай", "BKK": "Бангкок", "AYT": "Анталья",
    "BCN": "Барселона", "HKT": "Пхукет",
}
DESTINATION_ALIASES = {"Казань": r"Казан[ьи]", "Анталья": r"Анталь[яюеи]", "Барселона": r"Барселон[аеуы]",
                       "Калининград": r"Калининград(?:а|е|у|ом)?",
                       "Горный Алтай": r"Горн(?:ый|ом|ого) Алта[йея]"}
ORIGINS = {"Moscow": "Москва", "St Petersburg": "Санкт-Петербург"}
ORIGINS_GEN = {"Moscow": "Москвы", "St Petersburg": "Санкт-Петербурга"}
ORIGIN_ALIASES = {
    "москва": "Moscow", "москвы": "Moscow", "москву": "Moscow",
    "санкт-петербург": "St Petersburg", "санкт-петербурга": "St Petersburg",
    "петербург": "St Petersburg", "петербурга": "St Petersburg",
    "питер": "St Petersburg", "питера": "St Petersburg",
    "moscow": "Moscow", "saint petersburg": "St Petersburg", "st petersburg": "St Petersburg",
}


class TripRequestDelta(BaseModel):
    """Поля заявки, которые удалось понять из последней реплики пользователя.

    Любое поле null, если в реплике о нём ничего не сказано. Не выдумывать.
    """

    model_config = ConfigDict(extra="forbid")

    destination_code: str | None = Field(
        default=None,
        description="Код IATA направления: RGK Горный Алтай, AER Сочи, KZN Казань, "
                    "KGD Калининград, IST Стамбул, DXB Дубай, BKK Бангкок, AYT Анталья, "
                    "BCN Барселона, HKT Пхукет. null, если город не назван или его нет в списке.",
    )
    origin_city: str | None = Field(
        default=None,
        description="Город вылета: 'Moscow' или 'St Petersburg'. 'Moscow' также при «неважно/любой/"
                    "без разницы». Если назван другой город — верни его по-русски как назвал "
                    "пользователь. null, если город вылета не назван. Не угадывай город.",
    )
    budget_currency: str | None = Field(
        default=None,
        description="Код валюты бюджета, если названа явно: USD доллары, EUR евро, RUB рубли. "
                    "null, если валюта не названа. Сам валюту не пересчитывай.",
    )
    round_trip: bool | None = Field(
        default=None, description="true для туда-обратно, false для «в одну сторону». null, если не сказано.",
    )
    nights: int | None = Field(
        default=None, ge=1, le=365,
        description="Число ночей. «на недельку»=7, «дней на 5»=5, «пара недель»=14, «на N дней»=N. "
                    "null, если не сказано.",
    )
    travelers_count: int | None = Field(
        default=None, ge=1, le=200,
        description="Сколько человек. «вдвоём/пара»=2, «нас трое»=3, «один»=1. null, если не сказано.",
    )
    rooms_count: int | None = Field(default=None, ge=1, description="Число гостиничных номеров, отдельно от гостей.")
    min_stars: int | None = Field(default=None, ge=0, le=5, description="Минимум звёзд отеля, если назван явно.")
    quiet_hotel: bool | None = Field(default=None, description="Нужен ли тихий отель, если указано явно.")
    budget_rub: int | None = Field(
        default=None, ge=1,
        description="Бюджет в рублях. «тысяч 150»/«150к»=150000, «полтора миллиона»=1500000. null, если не сказано.",
    )
    budget_per_person: bool | None = Field(
        default=None, description="true, если названная сумма бюджета рассчитана на одного человека.",
    )
    baggage_required: bool | None = Field(
        default=None, description="true если нужен багаж, false если хватит ручной клади. null, если не сказано.",
    )
    flight_needed: bool | None = Field(
        default=None,
        description="false, если едет на машине/поезде или сказал «билет не нужен», «без перелёта», "
                    "«только отель». true, если билет или перелёт нужен. null, если не сказано.",
    )
    cheaper: bool | None = Field(
        default=None,
        description="true, если просит дешевле: «дай поменьше цену», «подешевле», «самый дешёвый».",
    )
    with_child: bool | None = Field(
        default=None,
        description="true, если едет ребёнок: «с ребёнком», «ребёнку 6 лет», «дети», «семья с детьми». "
                    "false, если сказал «без детей». null, если не сказано.",
    )
    no_night_arrival: bool | None = Field(
        default=None, description="true, если просит без ночных прилётов. null, если не сказано.",
    )
    no_early_departure: bool | None = Field(
        default=None, description="true, если просит без раннего вылета. null, если не сказано.",
    )
    short_layover: bool | None = Field(
        default=None,
        description="true, если плохо переносит пересадки или просит стыковку до 2 часов. null, если не сказано.",
    )
    tour_requested: bool | None = Field(
        default=None, description="true, если просит подобрать или оформить пакетный тур. null, если не сказано.",
    )
    start_date: str | None = Field(
        default=None,
        description="Дата начала поездки ГГГГ-ММ-ДД, если названа («с 3 августа», «вылетаем 2026-08-03»). "
                    "Год бери 2026, если не назван. Если названы начало и конец — верни start_date "
                    "и nights разницей. null, если дата не названа.",
    )
    visa_risk: bool | None = Field(
        default=None,
        description="true, если для конкретной поездки есть сомнение по визе, паспорту, документам "
                    "или возрасту участника. Общий вопрос о правилах не ставит риск. Иначе null.",
    )
    end_date: str | None = Field(
        default=None,
        description="Дата конца поездки ГГГГ-ММ-ДД, если названа («по 17 декабря»). Год бери 2026, "
                    "если не назван. null, если не названа.",
    )
    buy_requested: bool | None = Field(
        default=None,
        description="true, если просит купить, забронировать или оформить заказ: «покупай», «бронируй». "
                    "null, если не сказано.",
    )
    why_price: bool | None = Field(
        default=None,
        description="true, если спрашивает, почему такая цена или из чего она складывается. null, если не сказано.",
    )
    hotel_change: Literal["different", "more_expensive"] | None = Field(
        default=None,
        description="different, если просит заменить показанный отель; more_expensive, если просит отель дороже. "
                    "Вопрос о цене текущего отеля не является заменой. Иначе null.",
    )
    package_price: bool | None = Field(
        default=None,
        description="true, если спрашивает, что входит в цену именно пакетного тура или как она рассчитана. Иначе null.",
    )
    capabilities: bool | None = Field(
        default=None,
        description="true, если спрашивает, кто ты, что умеешь, чем поможешь. null, если не сказано.",
    )
    side_question: str | None = Field(
        default=None,
        description="Текст вопроса пользователя, если реплика — вопрос о правилах, данных, услугах "
                    "или посторонняя тема, а не изменение заявки. null, если это не вопрос.",
    )
    local_scope: Literal["maps", "transit", "places", "weather", "reminder"] | None = Field(
        default=None,
        description="Неподдерживаемый запрос к картам, местному транспорту, соседним заведениям, "
                    "актуальной погоде или дорожным уведомлениям. Если речь только о таком запросе, "
                    "верни один local_scope, не заполняй параметры тура. Иначе null.",
    )
    confirm: bool | None = Field(
        default=None,
        description="true, если соглашается с предложением в последнем вопросе: «да», «подними», "
                    "«давай», «точно». null, если согласия нет.",
    )
    pool: bool | None = Field(default=None, description="true, если нужен бассейн.")
    sauna: bool | None = Field(default=None, description="true, если нужна сауна или спа.")
    air_conditioning: bool | None = Field(default=None, description="true, если нужен кондиционер.")
    parking: bool | None = Field(default=None, description="true, если нужна парковка.")
    beach: bool | None = Field(default=None, description="true, если нужен отель у моря/на пляже.")
    family_room: bool | None = Field(default=None, description="true, если нужен семейный номер.")
    breakfast: bool | None = Field(default=None, description="true, если нужен завтрак.")
    direct_only: bool | None = Field(default=None, description="true, если только прямой рейс.")
    free_cancellation: bool | None = Field(default=None, description="true, если нужна бесплатная отмена.")
    reset: bool | None = Field(
        default=None, description="true, если пользователь хочет начать заново / сбросить всё.",
    )


EXTRACT_PROMPT = """Ты помощник-турагент. Из реплики пользователя извлеки параметры поездки
в структуру. Понимай естественную речь и разговорные формы: «на недельку» = 7 ночей,
«дней на 5» = 5, «вдвоём» = 2 человека, «нас трое» = 3, «тысяч 150» = 150000 рублей,
«неважно откуда» = Moscow. Заполняй только то, что пользователь явно сказал в ЭТОЙ реплике;
остальное оставляй null. Ничего не выдумывай. Город переводи в код только из заданного списка;
если город не из списка — destination_code = null.
Если в контексте есть вопрос, короткий ответ («нужен», «ничего не надо», «да», «10 тысяч»)
относи к этому вопросу, а не оставляй null.
Если пользователь сообщает другие параметры поездки, записывай их тоже, даже если последний вопрос был о другом.
Голое число относится только к полю последнего вопроса. Если спросили ночи, «1000» означает
недопустимую длительность, а не бюджет. Не придумывай денежный смысл числа.
Короткое «туда» в ответ на вопрос о билетах означает перелёт в одну сторону.
Не меняй направление или город вылета на основании уже записанной заявки или вариантов из вопроса.
Копировать значение из прошлого контекста в новую дельту запрещено.
«на машине», «поеду на машине», «на авто», «поездом», «без билета», «билет не нужен»,
«только отель» = flight_needed false.
«Я только», «только я», «я один», «я одна» означают одного путешественника.
При изменении только бюджета оставляй flight_needed = null.
«дешевле», «поменьше цену», «самый дешёвый» без конкретной суммы = cheaper true.
Если пользователь назвал новый лимит («ужмёмся до 205 тысяч»), верни budget_rub, а cheaper оставь null.
Цена предложения в вопросе не является бюджетом. Для лимита на человека укажи budget_per_person=true,
а в budget_rub запиши лимит на одного. Если указан и общий лимит, верни общий.
«да», «подними», «давай», «точно» в ответ на предложение = confirm true.
При согласии с предложением не повторяй сумму в budget_rub, ставь только confirm.
«давай с багажом», «давай на багаж», «с багажом» = baggage_required true.
«с ребёнком», «ребёнку N лет», «дети» = with_child true; «без детей» = false.
«без ночных прилётов» = no_night_arrival true; «без раннего вылета» = no_early_departure true.
«плохо переношу пересадки», «стыковка до 2 часов» = short_layover true.
«оформи тур», «пакетный тур» = tour_requested true.
Сомнение в визе, паспорте, документах или возрасте конкретного участника = visa_risk true.
Вопрос о визовых правилах в общем = side_question, без visa_risk.
«покупай», «бронируй», «оформи заказ» = buy_requested true.
Не принимай поиск маршрута на карте, расстояния, парковки по адресу, заправки, аптеки,
местного автобуса, текущей погоды или дорожного уведомления за подбор перелёта и отеля.
Для такого отдельного запроса верни только local_scope с подходящей категорией. Поездка поездом
с запросом отеля и пожелание о парковке при отеле — обычная заявка, не local_scope.
Если названы даты начала и конца — верни обе как названы, даже если конец не позже начала.
Изменение только длительности даёт nights без end_date. При «начни новую заявку» ставь reset=true
и извлеки все указанные параметры новой поездки.
Даты и числа не означают удобства: завтрак, багаж, прямой рейс ставь только при явных словах о них.
Вопрос о наличии удобства не делает его обязательным. При снятии требования верни false для этого удобства.
Вопрос «что входит в цену пакетного тура?» = why_price true и package_price true.
Другие вопросы «из чего складывается цена?» = why_price true. Для этих вопросов side_question = null.
«А отель не изменишь?», «покажи другой отель» = hotel_change different.
«Отель хочу дороже», «можно гостиницу подороже?» = hotel_change more_expensive.
При замене отеля why_price и side_question оставляй null и извлекай новый бюджет, если он указан.
Если реплика — вопрос о правилах, данных, услугах или посторонняя тема, а не изменение заявки,
верни side_question текстом вопроса и остальные поля null, кроме исключений выше.
Гипотетические вопросы о правилах, например «Можно ли предложить семье с ребёнком билет без багажа?»,
это только side_question. Упомянутые в условии ребёнок, багаж и бюджет не меняют заявку пользователя.
Вопросы «какие отели/рейсы есть в городе» — это side_question; город в таком вопросе верни
ещё и в destination_code.
Валюту не пересчитывай: бюджет в долларах/евро/иной валюте = budget_currency код валюты,
budget_rub оставь null. Рубли = RUB или null.
Названия городов возвращай по-русски, латиницей только коды IATA в destination_code.
Город вылета не угадывай: origin_city только при явном названии или «неважно откуда»."""

def nights_word(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return "ночь"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return "ночи"
    return "ночей"


AMENITY_FIELDS = {
    "pool": "pool_required", "sauna": "sauna_required",
    "air_conditioning": "air_conditioning_required", "parking": "parking_required",
    "beach": "beach_required", "family_room": "family_room_required",
    "breakfast": "breakfast_required", "direct_only": "direct_only",
    "free_cancellation": "free_cancellation_required",
}
AMENITY_TERMS = {
    "pool": "бассейн", "sauna": "саун|спа", "air_conditioning": "кондиционер", "parking": "парков",
    "beach": "пляж|у моря", "family_room": "семейн", "breakfast": "завтрак", "direct_only": "прям",
    "free_cancellation": "отмен",
}

NUMBER = r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[,.]\d+)?"
SCALE_WORD = r"млн\b|миллион\w*\b|тыс(?:яч\w*)?\.?"
MONEY = re.compile(
    rf"(?<!\d)(?:\b(?P<prefix_scale>{SCALE_WORD})\s+)?(?P<amount>{NUMBER})(?!\d)\s*"
    rf"(?P<scale>{SCALE_WORD}|к\b)?\s*"
    r"(?P<currency>₽|руб\w*|usd\b|доллар\w*|eur\b|евро\b|gbp\b|€|\$)?"
)
PER_PERSON = re.compile(r"\s*(?:на|с|за)\s+(?:одного\s+)?(?:человека|чел\.?|каждого|каждому)\b")
GROUP_BUDGET = re.compile(r"\s*(?:за|на)\s+(?:всю поездку|двоих|троих|четверых|всех|все номера|оба номера)\b")
BUDGET_INTENT = re.compile(r"\b(?:бюджет\w*|лимит\w*|потолок|максимум|предел|ужм[её]мся|потрат\w*|"
                           r"повыс\w*|сниз\w*|подним\w*|подними|есть только|у меня только|на вс[её]|сумма за двоих)\b")
BUDGET_REFUSAL = re.compile(
    r"\b(?:не (?:поднима\w*|повыша\w*|увеличива\w*)|(?:бюджет|лимит) (?:пока )?не меня\w*|"
    r"(?:повыш\w*|поднима\w*|увелич\w*)[^.!?]{0,40}\bне (?:разреш\w*|соглас\w*|буд\w*)|"
    r"(?:лимит|бюджет) оста[её]тся|оставь (?:бюджет|лимит|\d+))\b"
)
HOTEL = r"\b(?:отел\w*|гостиниц\w*|hotel)\b"
HOTEL_WORD = re.compile(HOTEL, re.I)
HOTEL_KEEP = re.compile(
    rf"\b(?:не (?:заменяй|меняй|менять|изменяй)|оставь (?:тот же |этот )?)\s*{HOTEL}|"
    rf"{HOTEL}\s+(?:оставь|не (?:заменяй|меняй|менять|изменяй))\b|\bkeep the same hotel\b", re.I,
)
HOTEL_REPLACE = re.compile(
    rf"\b(?:друг(?:ой|ую)|different|another)\s+{HOTEL}|"
    rf"\b(?:поменя\w*|замен\w*|смени\w*|измен\w*|change|replace|switch)\s+(?:(?:этот|текущий|мой|the|my)\s+)?{HOTEL}|"
    rf"{HOTEL}\s+(?:(?:не|можно)\s+)?(?:поменя\w*|замен\w*|смен\w*|измен\w*|другой)\b", re.I,
)
HOTEL_UPGRADE = re.compile(
    rf"{HOTEL}\s+(?:(?:хочу|нужен|нужна|чуть|немного)\s+)*\b(?:дороже|подороже)\b|"
    rf"\b(?:дороже|подороже|pricier|more expensive)\s+{HOTEL}", re.I,
)
PRICE_QUESTION = re.compile(r"\b(?:почему|из чего|сколько стоит|насколько дороже|why|how much)\b", re.I)
ORIGIN_MENTION = re.compile(r"\b(?<!не )из\s+([а-яё][а-яё-]*)")
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
WRITTEN_DATE = re.compile(rf"\b(\d{{1,2}})\s+({'|'.join(MONTHS)})\s+(\d{{4}})\b")
DATE_MENTION = re.compile(rf"\b(?:{'|'.join(MONTHS)}|сегодня|завтра|послезавтра|today|tomorrow|понедельник|вторник|среду|четверг|"
                          r"пятницу|субботу|воскресенье|через|\d{1,2}-го)\b|\b\d{1,2}[./]\d{1,2}\b")
TRIP_RESET = re.compile(r"\b(?:нач(?:ни|нем|нём|ать)\s+(?:новую заявку|с нуля)|"
                        r"(?:прошлую|старую|эту)\s+(?:поездку|заявку)\s+(?:отмен\w*|сброс\w*)|"
                        r"отменяю\s+(?:прошлую|старую|эту)\s+(?:поездку|заявку))\b")
COUNT_WORDS = {"один": 1, "одна": 1, "одного": 1, "два": 2, "двое": 2, "вдвоём": 2, "вдвоем": 2,
               "двух": 2, "две": 2, "три": 3, "трое": 3, "втроём": 3, "четыре": 4, "четверо": 4}
PARTY_COUNT = re.compile(r"\b(?:всего\s+(\d+|двое|трое|четверо)|(?:нас|снова)\s+(\d+|двое|трое|четверо)|"
                         r"(?<!ни )(\d+|один|одна|двое|два|двух|три|трое|четыре|четверо)\s+"
                         r"(?:человек\w*|взросл\w*|путешественни\w*)|"
                         r"(вдво[её]м|втроём))\b")
SOLO = re.compile(r"^\s*я только[.!?\s]*$|\b(?:только я|(?:я|еду|лечу) (?:один|одна)|"
                  r"(?:i am|i'm) travelling alone|just me)\b")
NO_CHILD = re.compile(r"\b(?:без детей|детей нет|дети не едут|реб[её]нок не едет|(?:все|оба) взрослые)\b")
CHILD = re.compile(r"\b(?:с реб[её]нком|реб[её]нок|реб[её]нка|реб[её]нку|дети)\b")
ROUND_TRIP = re.compile(r"\bтуда(?:\s+(?:и\s+)?|[-–—])обратно\b")
ONE_WAY = re.compile(r"\b(?:в одну сторону|только (?:билет )?туда|обратн\w* не покупа\w*)\b")
NIGHTS = re.compile(r"\b(?:на|ровно|сделай|оставь)\s+(\d+|одну|две|три|пять|шесть|семь)\s+(?:ноч\w*|суток|дня|дней)\b")
WEEK_STAY = re.compile(r"\b(?:на|ровно)\s+(?:одну\s+)?недел(?:ю|ьку)\b|^\s*недел(?:ю|ьку)[.!?\s]*$")
NIGHT_COUNTS = {"одну": 1, "одной": 1, "две": 2, "три": 3, "пять": 5, "шесть": 6, "семь": 7}
ROOMS = re.compile(r"\b(\d+|один|два|две|три|четыре)\s+(?:двухместн\w* |семейн\w* )?номер\w*\b")
STARS = re.compile(r"(?<!\d)([1-5])(?:\s*\*|(?!\d)\s+зв[её]зд\w*)|\b(пяти|четыр[её]х|тр[её]х)зв[её]здоч\w*")


NO_FLIGHT = re.compile(
    r"\b(?:на (?:машине|авто|автомобиле|поезде)|машиной|автомобилем|поездом|"
    r"без (?:билетов?|перел[её]та)|(?:билет|перел[её]т) не нужен|билеты не нужны|"
    r"не нуж(?:ен|ны) (?:билет\w*|перел[её]т)|только отель)\b"
)
FLIGHT_REQUEST = re.compile(
    r"\b(?:(?:нуж\w*|добав\w*|верн\w*|с|прямой) (?:билет\w*|перел[её]т\w*)|"
    r"(?:билет\w*|перел[её]т) нуж\w*|(?:по)?летим)\b"
)


def money_amount(match: re.Match) -> int:
    value = Decimal(re.sub(r"\s", "", match["amount"]).replace(",", "."))
    scale = match["scale"] or match["prefix_scale"]
    if scale and scale.startswith(("млн", "миллион")):
        return int(value * 1_000_000)
    return int(value * (1000 if scale else 1))


def hotel_change_intent(text: str) -> Literal["different", "more_expensive"] | None:
    if not HOTEL_WORD.search(text) or HOTEL_KEEP.search(text) or PRICE_QUESTION.search(text):
        return None
    if HOTEL_UPGRADE.search(text):
        return "more_expensive"
    if HOTEL_REPLACE.search(text):
        return "different"
    return None


def _money_outside_dates(message: str) -> list[re.Match]:
    dates = [m.span() for pattern in (ISO_DATE, WRITTEN_DATE) for m in pattern.finditer(message)]
    count_unit = re.compile(r"\s*(?:ноч\w*|час\w*|сут\w*|дня|дней|человек\w*|взросл\w*|номер\w*|лет|год\w*|зв[её]зд\w*|км)\b")
    return [m for m in MONEY.finditer(message)
            if not any(start <= m.start() < end for start, end in dates)
            and (m["currency"] or m["scale"] or m["prefix_scale"] or not count_unit.match(message, m.end()))]


def _ground_budget(delta: TripRequestDelta, message: str) -> None:
    amounts = _money_outside_dates(message)
    if not amounts:
        return
    budget = BUDGET_INTENT.search(message)
    scoped = [amount for amount in amounts if amount["currency"] or amount["scale"]
              or amount["prefix_scale"] or budget]
    per_person = next((amount for amount in scoped if PER_PERSON.match(message, amount.end())), None)
    group = next((amount for amount in scoped if GROUP_BUDGET.match(message, amount.end())), None)
    chosen = group or per_person
    if chosen is None and budget:
        candidates = [amount for amount in scoped if 0 <= amount.start() - budget.end() <= 45]
        if candidates:
            chosen = candidates[-1] if re.match(r"\s+от\b", message[budget.end():]) else candidates[0]
    if chosen is None and delta.reset:
        explicit = [amount for amount in scoped if amount["currency"]]
        if len(explicit) == 1:
            chosen = explicit[0]
    if chosen is None:
        chosen = next((amount for amount in scoped if amount["currency"] and re.search(r"\bдо\s*$", message[:amount.start()])), None)
    if chosen is None and len(scoped) == 1:
        amount = scoped[0]
        if (amount["currency"] or amount["scale"] or amount["prefix_scale"]) and not (
            message[:amount.start()].strip() or message[amount.end():].strip(" .!?")
        ):
            chosen = amount
    if chosen is None:
        return
    currency = chosen["currency"] or ""
    delta.budget_currency = ("USD" if currency in {"usd", "$"} or currency.startswith("доллар") else
                             "EUR" if currency in {"eur", "€", "евро"} else "GBP" if currency == "gbp" else "RUB")
    delta.budget_rub = money_amount(chosen) if delta.budget_currency == "RUB" else None
    delta.budget_per_person = chosen is per_person


def _ground_fields(delta: TripRequestDelta, message: str, req: dict) -> None:
    if HOTEL_KEEP.search(message) or PRICE_QUESTION.search(message) or not HOTEL_WORD.search(message):
        delta.hotel_change = None
    else:
        delta.hotel_change = hotel_change_intent(message) or delta.hotel_change
        if delta.hotel_change:
            delta.why_price = delta.package_price = delta.side_question = None
    if TRIP_RESET.search(message):
        delta.reset = True
    if ROUND_TRIP.search(message):
        delta.round_trip = True
    if ONE_WAY.search(message):
        delta.round_trip = False
    if re.search(r"\b(?:багаж не нуж\w*|без багажа|только ручная кладь)\b", message):
        delta.baggage_required = False
    elif re.search(r"\b(?:с багажом|багаж (?:нуж\w*|включить))\b", message):
        delta.baggage_required = True
    elif re.search(r"\b(?:(?<!не )с ручной кладью|(?:только|достаточно|хватит) ручн(?:ая|ой) клад[ьи])\b", message):
        delta.baggage_required = False
    if NO_CHILD.search(message):
        delta.with_child = False
    elif CHILD.search(message):
        delta.with_child = True
    elif "with_child" in req or not re.search(r"\b(?:сын\w*|доч\w*|малыш\w*|подрост\w*|несовершеннолетн\w*|взросл\w*)\b", message):
        delta.with_child = None
    if re.search(r"паспорт|виз\w*|документ\w*", message) and re.search(
        r"сомнен|может не подойти|истека\w*|нужно провер|проверить надо|не проверен", message,
    ):
        delta.visa_risk = True
    rooms = ROOMS.search(message)
    if rooms:
        delta.rooms_count = int(rooms[1]) if rooms[1].isdigit() else COUNT_WORDS[rooms[1]]
    else:
        delta.rooms_count = None
    stars = STARS.search(message)
    if stars:
        delta.min_stars = int(stars[1]) if stars[1] else {"пяти": 5, "четырёх": 4, "четырех": 4, "трёх": 3, "трех": 3}[stars[2]]
    elif not re.search(r"зв[её]зд", message):
        delta.min_stars = None
    if re.search(r"\bтишин\w*|\bтих\w*\s+(?:номер|отел)|\bшумн\w*.*не предлагай", message):
        delta.quiet_hotel = True
    elif not re.search(r"тих|шум|тишин", message):
        delta.quiet_hotel = None
    counts = PARTY_COUNT.findall(message)
    if counts:
        explicit_total = next((match[0] for match in counts if match[0]), None)
        token = explicit_total or next(value for match in counts for value in match if value)
        if explicit_total or delta.with_child is not True or not re.search(r"\bи реб[её]нок\b", message):
            delta.travelers_count = int(token) if token.isdigit() else COUNT_WORDS[token]
    elif SOLO.search(message) and delta.with_child is not True:
        delta.travelers_count = 1
    elif req.get("travelers_count") and (rooms or not re.search(r"\b(?:нас|состав|ед[еу]т|человек\w*|взросл\w*|один|одна)\b", message)):
        delta.travelers_count = None
    dates = ISO_DATE.findall(message)
    if not dates:
        dates = [f"{year}-{MONTHS.index(month) + 1:02d}-{int(day):02d}"
                 for day, month, year in WRITTEN_DATE.findall(message)]
    if len(dates) == 2:
        reverse = "выезд" in message and "заезд" in message and message.index("выезд") < message.index("заезд")
        delta.start_date, delta.end_date = dates[::-1] if reverse else dates
    elif len(dates) == 1 and "выезд" in message and "заезд" not in message:
        delta.start_date, delta.end_date = None, dates[0]
    elif len(dates) == 1 and (re.search(rf"\b(?:с|on|заезд(?:а| на)?)\s+{re.escape(dates[0])}\b", message)
                             or message.strip(" .!?") == dates[0]):
        delta.start_date = dates[0]
        delta.end_date = None
    elif req.get("start_date") and not dates and not DATE_MENTION.search(message):
        delta.start_date = delta.end_date = None
    if not dates and re.search(r"\b(?:заезд\s+)?завтра\b", message) and "выезд завтра" not in message:
        delta.start_date = (date.today() + timedelta(days=1)).isoformat()
    elif not dates and re.search(r"\bсегодня\b", message) and "выезд сегодня" not in message:
        delta.start_date = date.today().isoformat()
    elif not dates and re.search(r"\bпослезавтра\b", message) and "выезд послезавтра" not in message:
        delta.start_date = (date.today() + timedelta(days=2)).isoformat()
    duration = NIGHTS.search(message) or re.search(r"\b(\d+)\s+nights?\b", message)
    if not duration:
        duration = re.search(r"\b(?:сократ\w*|уменьш\w*)\s+(?:поездк\w*|срок)\s+до\s+"
                             r"(\d+|одной|две|три|пять|шесть|семь)\s+(?:ноч\w*|суток|дня|дней)\b", message)
    if not duration and req.get("nights"):
        duration = re.search(r"\bвместо \d+ ноч\w* сделай (\d+|две|три)\b", message)
    week = WEEK_STAY.search(message)
    if duration or week:
        token = duration[1] if duration else "7"
        delta.nights = int(token) if token.isdigit() else NIGHT_COUNTS[token]
        if len(dates) < 2 and not (dates and "выезд" in message):
            delta.end_date = None
            if not dates and re.search(r"\b(?:тот же|та же|сохрани|прежн\w*)\b", message) and "завтра" not in message:
                delta.start_date = None
    elif req.get("nights") and not re.search(r"\b(?:ноч\w*|сут\w*|дней|дня|недел\w*)\b", message):
        delta.nights = None
    if req.get("end_date") and re.search(r"\bвыезд на сутки позже\b", message):
        try:
            delta.start_date, delta.nights = None, None
            delta.end_date = (date.fromisoformat(req["end_date"]) + timedelta(days=1)).isoformat()
        except ValueError:
            pass
    if delta.origin_city:
        alias = ORIGIN_ALIASES.get(delta.origin_city.casefold(), delta.origin_city)
        evidence = any(value == alias and re.search(rf"\b{re.escape(name)}\b", message)
                       for name, value in ORIGIN_ALIASES.items())
        if not evidence and not re.search(r"\b(?:из\s+|неважно откуда|любой город|без разницы)", message):
            delta.origin_city = None
    for origin in ORIGIN_MENTION.finditer(message):
        if origin[1] in ORIGIN_ALIASES or re.search(r"\b(?:вылет\w*|рейс\w*|теперь|летим|билет\w*|^\s*)\s*$",
                                            message[:origin.start()]):
            delta.origin_city = ORIGIN_ALIASES.get(origin[1], origin[1].capitalize())
            break
    _ground_budget(delta, message)
    relative = re.search(r"\b(?:бюджет\w*\s+)?(?P<verb>сократ\w*|уменьш\w*|сниз\w*|увелич\w*|повыс\w*|подним\w*)\s+(?:бюджет\w*\s+)?на\s+", message)
    if relative and req.get('budget_rub') and (amount := MONEY.match(message, relative.end())) and not delta.budget_currency in {'USD','EUR','GBP'}:
        delta.budget_rub = req['budget_rub'] + (-1 if re.match(r'сократ|уменьш|сниз',relative['verb']) else 1) * money_amount(amount)
        delta.budget_per_person = False
    if not any(m["currency"] or m["scale"] or m["prefix_scale"]
               for m in _money_outside_dates(message)) and not re.search(
        r"\b(?:бюджет|лимит|рубл\w*|тысяч\w*|миллион\w*)\b", message,
    ) and not BUDGET_INTENT.search(message):
        delta.budget_rub = delta.budget_currency = delta.budget_per_person = None
    for field, term in AMENITY_TERMS.items():
        feature = rf"\b(?:{term})\w*\b"
        feature_off = (
            rf"\b(?:без|сними\w*(?: требовани\w*)?|(?:можно|давай) без)\s+{feature}|"
            rf"{feature}\s+(?:(?:теперь |совсем |больше )*не\s*(?:нуж\w*|обязател\w*|важ\w*)|"
            r"по возможности|(?:вс[её] ещ[её] )?только пожелание)"
        )
        if re.search(feature_off, message):
            setattr(delta, field, False)
        elif ("?" not in message or re.search(r"\b(?:подбер\w*|подбир\w*|подобра\w*|найди|хочу|ищу)\b", message)) and re.search(
            rf"\b(?:с|нуж\w*|обязател\w*)\s+{feature}|{feature}\s+(?:нуж\w*|обязател\w*)\b", message,
        ):
            setattr(delta, field, True)
        elif not re.search(feature, message) or getattr(delta, field) is False:
            setattr(delta, field, None)
    for field in ("no_early_departure", "no_night_arrival", "short_layover"):
        evidence = {"no_early_departure": "ранн", "no_night_arrival": "ночн", "short_layover": "пересад"}[field]
        if evidence not in message and getattr(delta, field) is not None:
            setattr(delta, field, None)
    if re.search(r"\bпересад\w*[^.!?]{0,40}\b(?:максимум|до|не (?:дольше|больше))\s+2\s*час\w*\b", message):
        delta.short_layover = True
    if "никаких ограничений по времени вылета" in message:
        delta.no_early_departure = False
    grounded_destination = None
    for code, city in DESTINATIONS.items():
        spelling = DESTINATION_ALIASES.get(city, re.escape(city)).casefold()
        if re.search(rf"\b(?<!вместо )(?<!не в )(?<!не )(?:{spelling}|{CITY_EN[code].casefold()}|{code.casefold()})\b", message):
            grounded_destination = code
            break
    if grounded_destination:
        delta.destination_code = grounded_destination
    elif delta.destination_code in DESTINATIONS:
        delta.destination_code = None
    if delta.destination_code and delta.destination_code not in DESTINATIONS and req.get("destination"):
        names = re.findall(r"[а-яё]{3,}", delta.destination_code.casefold())
        mentions_name = any(re.search(rf"(?:^\s*|\bв\s+){re.escape(name)}\b", message) for name in names)
        destination_intent = re.search(r"\b(?:выбери|направление|теперь в|(?:едем|летим|хотим) в)\b", message)
        if not (mentions_name or destination_intent):
            delta.destination_code = None


def apply_delta(req: dict, delta: TripRequestDelta, *, text: str | None = None) -> dict:
    """Влить распознанные поля в накопленную заявку (не затирая уже known значения null-ами)."""
    if text is not None:
        message = text.casefold()
        _ground_fields(delta, message, req)
        no_flight = NO_FLIGHT.search(message)
        if (FLIGHT_REQUEST.search(message) or ROUND_TRIP.search(message) or ONE_WAY.search(message)) and (
            not no_flight or "вместо поезда" in message
        ):
            delta.flight_needed = True
        elif no_flight:
            delta.flight_needed = False
        elif delta.budget_rub is not None or delta.budget_currency or delta.cheaper or delta.confirm:
            if delta.round_trip is None:
                delta.flight_needed = None
    if delta.reset:
        req.clear()
    if delta.visa_risk:
        req["visa_risk"] = True
    if delta.destination_code:
        if delta.destination_code in DESTINATIONS:
            req["destination"] = delta.destination_code
            req.pop("unknown_destination", None)
        else:
            # Модель распознала город, которого нет в наших данных — честно помечаем
            # и сбрасываем прежнее направление, чтобы не подбирать молча не туда.
            req["unknown_destination"] = delta.destination_code
            req.pop("destination", None)
    if delta.origin_city:
        delta.origin_city = ORIGIN_ALIASES.get(delta.origin_city.casefold(), delta.origin_city)
    if delta.origin_city in ORIGINS:
        req["origin_city"] = delta.origin_city
        req.pop("origin_named", None)
    elif delta.origin_city:
        named = delta.origin_city.casefold().replace("ё", "е")
        if any(word in named for word in ("неважно", "любой", "без разницы")):
            req["origin_city"] = "Moscow"
            req.pop("origin_named", None)
        else:
            req["origin_named"] = delta.origin_city
            req.pop("origin_city", None)
    foreign = bool(delta.budget_currency and delta.budget_currency.upper() != "RUB")
    if foreign:
        req["budget_currency"] = delta.budget_currency.upper()
        req.pop("budget_rub", None)
        req.pop("budget_per_person_rub", None)
    elif delta.budget_rub is not None:
        req.pop("budget_currency", None)
    if delta.budget_rub is not None:
        req.pop("budget_confirmed", None)
        req.pop("suggested_budget", None)
        if not foreign and delta.budget_per_person:
            req["budget_per_person_rub"] = delta.budget_rub
        else:
            req.pop("budget_per_person_rub", None)
    if delta.end_date is None and (delta.nights is not None or delta.start_date is not None and req.get("nights")):
        req.pop("end_date", None)
    for field_name in ("round_trip", "nights", "travelers_count", "rooms_count", "min_stars", "quiet_hotel", "budget_rub", "baggage_required",
                       "flight_needed", "with_child", "no_night_arrival", "no_early_departure",
                       "short_layover", "tour_requested", "start_date",
                       "end_date", "buy_requested", "why_price", "capabilities", "side_question"):
        if text is not None and field_name in {"buy_requested", "why_price", "capabilities", "side_question"}:
            continue
        value = getattr(delta, field_name)
        if value is None:
            continue
        if field_name == "budget_rub" and foreign:
            continue
        req[field_name] = value
    if delta.travelers_count == 1 and delta.with_child is not True:
        req["with_child"] = False
    if req.get("budget_per_person_rub"):
        if req.get("travelers_count"):
            req["budget_rub"] = req["budget_per_person_rub"] * req["travelers_count"]
        else:
            req.pop("budget_rub", None)
    if req.get("start_date") and req.get("end_date"):
        try:
            span = (date.fromisoformat(req["end_date"]) - date.fromisoformat(req["start_date"])).days
            req["nights"] = span
        except ValueError:
            req["nights"] = 0
    elif req.get("start_date") and req.get("nights", 0) > 0:
        try:
            req["end_date"] = (date.fromisoformat(req["start_date"]) + timedelta(days=req["nights"])).isoformat()
        except ValueError:
            pass
    amenities = req.setdefault("amenities", {})
    for delta_field, constraint_field in AMENITY_FIELDS.items():
        value = getattr(delta, delta_field)
        if value is True:
            amenities[constraint_field] = True
        elif value is False:
            amenities.pop(constraint_field, None)
    if not amenities:
        req.pop("amenities", None)
    return req


def recover_missing_trip_fields(req: dict, inputs: list[str]) -> None:
    """Восстановить явно названные условия без перезаписи текущих решений."""
    earlier = {}
    for text in inputs:
        apply_delta(earlier, TripRequestDelta(), text=text)

    fields = ("nights", "travelers_count", "with_child", "round_trip", "baggage_required", "rooms_count")
    missing = {field: earlier[field] for field in fields if field not in req and field in earlier}
    if "start_date" not in req and "end_date" not in req and earlier.get("start_date"):
        missing["start_date"] = earlier["start_date"]
    if not any(field in req for field in ("budget_rub", "budget_currency", "budget_per_person_rub")):
        if earlier.get("budget_per_person_rub"):
            missing.update(budget_rub=earlier["budget_per_person_rub"], budget_per_person=True)
        elif "budget_rub" in earlier:
            missing["budget_rub"] = earlier["budget_rub"]
    if missing:
        apply_delta(req, TripRequestDelta(**missing))
