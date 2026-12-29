"""Извлечение заявки на поездку из свободной речи через модель.

Регулярки не понимают живой язык («дней на 5», «неважно откуда», «тысяч 150»),
поэтому поля из реплики извлекает LLM со структурированным выводом. Накопленная
заявка хранится в UI между репликами; эта модель лишь обновляет её по новой фразе.
"""

from pydantic import BaseModel, ConfigDict, Field

DESTINATIONS = {
    "RGK": "Горный Алтай", "AER": "Сочи", "KZN": "Казань", "KGD": "Калининград",
    "IST": "Стамбул", "DXB": "Дубай", "BKK": "Бангкок", "AYT": "Анталья",
    "BCN": "Барселона", "HKT": "Пхукет",
}
ORIGINS = {"Moscow": "Москва", "St Petersburg": "Санкт-Петербург"}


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
        description="Город вылета: 'Moscow' или 'St Petersburg'. Если пользователь сказал "
                    "«неважно/любой/без разницы» — верни 'Moscow'. null, если не упомянут.",
    )
    round_trip: bool | None = Field(
        default=None, description="true для туда-обратно, false для «в одну сторону». null, если не сказано.",
    )
    nights: int | None = Field(
        default=None, ge=1, le=60,
        description="Число ночей. «на недельку»=7, «дней на 5»=5, «пара недель»=14. null, если не сказано.",
    )
    travelers_count: int | None = Field(
        default=None, ge=1, le=20,
        description="Сколько человек. «вдвоём/пара»=2, «нас трое»=3, «один»=1. null, если не сказано.",
    )
    budget_rub: int | None = Field(
        default=None, ge=1,
        description="Бюджет в рублях. «тысяч 150»/«150к»=150000, «полтора миллиона»=1500000. null, если не сказано.",
    )
    baggage_required: bool | None = Field(
        default=None, description="true если нужен багаж, false если хватит ручной клади. null, если не сказано.",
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
если город не из списка — destination_code = null."""

AMENITY_FIELDS = {
    "pool": "pool_required", "sauna": "sauna_required",
    "air_conditioning": "air_conditioning_required", "parking": "parking_required",
    "beach": "beach_required", "family_room": "family_room_required",
    "breakfast": "breakfast_required", "direct_only": "direct_only",
    "free_cancellation": "free_cancellation_required",
}


def apply_delta(req: dict, delta: TripRequestDelta, *, destinations=DESTINATIONS, origins=ORIGINS) -> dict:
    """Влить распознанные поля в накопленную заявку (не затирая уже known значения null-ами)."""
    if delta.reset:
        return {}
    req.pop("unknown_destination", None)
    if delta.destination_code:
        if delta.destination_code in destinations:
            req["destination"] = delta.destination_code
        else:
            # Модель распознала город, которого нет в наших данных — честно помечаем
            # и сбрасываем прежнее направление, чтобы не подбирать молча не туда.
            req["unknown_destination"] = delta.destination_code
            req.pop("destination", None)
    if delta.origin_city in origins:
        req["origin_city"] = delta.origin_city
    for field_name in ("round_trip", "nights", "travelers_count", "budget_rub", "baggage_required"):
        value = getattr(delta, field_name)
        if value is not None:
            req[field_name] = value
    amenities = req.setdefault("amenities", {})
    for delta_field, constraint_field in AMENITY_FIELDS.items():
        if getattr(delta, delta_field) is True:
            amenities[constraint_field] = True
        elif getattr(delta, delta_field) is False:
            amenities.pop(constraint_field, None)
    return req
