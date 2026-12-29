"""Состояние одной веб-сессии. История нужна для понимания реплик, не для подтверждения правил."""

import html
import logging
import re
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field

from pydantic import ValidationError

from travel_agent.agent.trip_request import TripRequestDelta, apply_delta
from travel_agent.rag.context import contextual_question
from ui.choices import Selection, option_numbers
from ui.dialog import ChatTurn, classify, mixed_question
from ui.routes import Routes
from ui.slots import SlotError, check_proposed_value, parse_relative, parse_slot, validate_fields, yes_no

logger = logging.getLogger(__name__)

QUESTIONS = {
    "round_trip": "Нужен обратный билет? Ответьте «да» или «только туда».",
    "nights": "На сколько ночей планируете поездку?",
    "travelers_count": "Сколько человек поедет?",
    "budget_rub": "Какой общий бюджет на поездку в рублях?",
    "baggage_required": "Нужен багаж? Ответьте «да» или «нет», если хватит ручной клади.",
}
EXAMPLES = {
    "nights": "Укажите от 1 до 60 ночей, например «5 ночей».",
    "travelers_count": "Укажите от 1 до 20 участников, например «3 человека».",
    "budget_rub": "Напишите общую сумму, например «150 000 ₽».",
    "round_trip": "Напишите «в одну сторону» или «туда и обратно».",
    "baggage_required": "Выберите «с багажом» или «ручная кладь».",
}
AMENITIES = {
    "pool_required": "бассейн", "sauna_required": "сауна", "beach_required": "у моря",
    "air_conditioning_required": "кондиционер", "family_room_required": "семейный номер",
    "parking_required": "парковка", "breakfast_required": "завтрак",
    "free_cancellation_required": "бесплатная отмена", "direct_only": "прямой рейс",
}
FOLLOWUP = re.compile(r"^(?:(?:а|и)\s+)?(?:если\b|в таком случае|при этом|тогда\b|для них\b|"
                      r"как насч[её]т|что насч[её]т|с этим|это\b|а (?:с|без|при|для|у) )", re.I)


HELP = """**Подбор и справка**

- /rules и вопрос — проверить документы. Например, «/rules Когда возможна бесплатная отмена?».
- После справки я могу предложить фильтр. Подтвердите его кнопкой, командой /apply или ответом «да» в следующем сообщении. «Нет» оставит заявку без изменений.
- /continue — вернуться к подбору с сохранёнными параметрами.
- /options — снова показать варианты. Можно спросить «Что входит во второй вариант?» или «Сравни первый и третий».
- /status — посмотреть заявку.
- /debug — посмотреть диагностику работы агента.
- /undo — отменить последнюю правку заявки. Бронирования в чате не оформляются.
- /reset — очистить заявку и историю для модели.
- /help — показать эти команды."""

SHOW = r"(?:покажи(?:те)?|выведи(?:те)?|повтори(?:те)?|напомни(?:те)?|дай|открой|верни)"
STATUS = re.compile(rf"(?:{SHOW} )?(?:мне )?(?:мо[июе] |текущую )?(?:заявк[ау]|параметры(?: поездки| заявки)?|"
                    rf"данные заявки)(?: {SHOW})?")
OPTIONS = re.compile(rf"(?:(?:{SHOW}|предложи|подбери|давай|снова|еще раз|мне|все|последние|мои|"
                     rf"вернемся|вернись|вернуться|обратно|назад|к) )*(?:вариант(?:ы|ам|ов)|предложения|"
                     rf"предложениям|подборк[еу]|поездку)(?: поездки| еще раз| снова| {SHOW})?")
RESUME = re.compile(r"(?:(?:а|ну|и|так|давай|давайте|обратно|назад|к|вернемся|вернись|вернуться) )*"
                    r"(?:что дальше|продолж(?:ить|им|ай|и)(?: подбор| поездку)?|дальше|подбор[у]?|поездке)")


@dataclass
class Reply:
    route: str
    text: str = ""
    question: str | None = None
    search: bool = False


@dataclass
class Conversation:
    routes: Routes
    req: dict = field(default_factory=dict)
    pending: str | None = None
    history: deque = field(default_factory=lambda: deque(maxlen=8))
    previous: deque = field(default_factory=lambda: deque(maxlen=8))
    topic: str = ""
    error: str = ""
    failures: int = 0
    selection: Selection | None = None
    offer: tuple[str, str, dict] | None = None

    def summary(self):
        r = self.req
        parts = []
        if "origin_city" in r:
            parts.append("вылет — " + self.routes.origin_name(r["origin_city"]))
        if "destination" in r:
            parts.append("направление — " + self.routes.destination_name(r["destination"]))
        if "round_trip" in r:
            parts.append("туда и обратно" if r["round_trip"] else "в одну сторону")
        if "nights" in r:
            parts.append(f"{r['nights']} ноч.")
        if "travelers_count" in r:
            parts.append(f"{r['travelers_count']} чел.")
        if "budget_rub" in r:
            parts.append(f"бюджет {r['budget_rub']:,} ₽".replace(",", " "))
        if "baggage_required" in r:
            parts.append("с багажом" if r["baggage_required"] else "ручная кладь")
        parts.extend(AMENITIES[k] for k in r.get("amenities", {}) if k in AMENITIES)
        return "В заявке " + ", ".join(parts).rstrip(".") + "." if parts else "Параметры поездки пока не указаны."

    def prompt(self):
        dest, origin = self.req.get("destination"), self.req.get("origin_city")
        if self.pending == "destination":
            cities = self.routes.destinations(origin)
            if not cities:
                return "Пока нет доступных маршрутов для подбора."
            return "Куда полетим? Доступны " + ", ".join(map(self.routes.destination_name, cities)) + "."
        if self.pending == "confirm_origin":
            city = self.routes.origin_name(self.routes.origins(dest)[0])
            return f"Для этого направления доступен один город вылета — {city}. Подходит?"
        if self.pending == "origin_city":
            return "Откуда вылетаете? Доступны " + ", ".join(map(self.routes.origin_name, self.routes.origins(dest))) + "."
        return QUESTIONS.get(self.pending, "")

    def _resume(self):
        self.topic, self.error, self.failures = "", "", 0
        if self.pending:
            return Reply("resume", self.summary() + "\n\n" + self.prompt())
        if self.selection is not None:
            return Reply("options", self.selection.body)
        return self._advance("resume")

    def buttons(self):
        """Доступные действия для последнего сообщения этой сессии."""
        if self.offer:
            return [(self.offer[1], "/apply"), ("Оставить как есть", "/continue"), ("Моя заявка", "/status")]
        choices = {
            "confirm_origin": [("Да, подходит", "да"), ("Другое направление", "нет")],
            "round_trip": [("Туда и обратно", "туда и обратно"), ("Только туда", "только туда")],
            "baggage_required": [("С багажом", "с багажом"), ("Ручная кладь", "ручная кладь")],
        }.get(self.pending, [])
        if self.selection and self.selection.options and not self.pending:
            choices.extend((f"Вариант {i}", f"/options {i}") for i in range(1, len(self.selection.options) + 1))
        choices.append(("Все варианты", "/options") if self.selection and not self.pending
                       else ("Продолжить подбор", "/continue"))
        if self.req:
            choices.append(("Моя заявка", "/status"))
        choices.extend([("Правила", "/rules"), ("Помощь", "/help")])
        return choices

    def _retry(self, reason):
        self.failures += 1
        self.error = reason
        if not self.pending:
            if self.selection:
                hint = ("Откройте /options или напишите номер варианта. Для изменения укажите параметр, "
                        "например «бюджет 180 тысяч». Поиск по документам — /rules.")
                if self.failures > 1:
                    return Reply("clarification", self.summary() + "\n\n" + hint)
            else:
                hint = "Напишите направление для подбора или задайте вопрос через /rules. Команды — /help."
            return Reply("clarification", reason + "\n\n" + hint)
        if self.failures == 1:
            return Reply("clarification", " ".join(filter(None, (reason, self.prompt()))))
        hint = EXAMPLES.get(self.pending, self.prompt())
        if self.failures >= 3:
            hint += " Можно поменять другой параметр или начать заново командой /reset."
        return Reply("clarification", f"{reason}\n\n{self.summary()}\n\n{hint}")

    def _advance(self, route, note=""):
        r = self.req
        dest, origin = r.get("destination"), r.get("origin_city")
        self.error, self.failures = "", 0
        if not dest:
            self.pending = "destination"
        elif not origin:
            self.pending = "confirm_origin" if len(self.routes.origins(dest)) == 1 else "origin_city"
        else:
            self.pending = next((name for name in QUESTIONS if name not in r), None)
        return Reply(route, " ".join(filter(None, (note, self.prompt()))), search=self.pending is None)

    def _reset(self):
        self.req = {}
        self.selection = None
        self.history.clear()
        self.previous.clear()
        self.topic = ""
        return self._advance("trip", "Начинаем заново.")

    def _memory(self, text):
        if re.search(r"повтор\w*|(?:ты|вы) (?:сказал\w*|ответил\w*)", text, re.I):
            for item in reversed(self.history):
                if item["assistant"] and item["route"] != "memory":
                    return Reply("memory", "Мой последний ответ в этом чате\n\n" + item["assistant"])
        pieces = [self.summary()]
        if self.error and self.pending:
            pieces.append(self.error)
        if self.history and re.search(r"сказал|писал|сообщени|спрашивал|реплик|запрос", text, re.I):
            # Показываем только реплики пользователя из его текущей сессии.
            recent = [item["user"] for item in list(self.history)[-3:]]
            pieces.append("Последние сообщения в этом чате\n\n" + "\n\n".join(
                "    " + html.escape(" ".join(line.split())) for line in recent))
        if self.pending:
            pieces.append(self.prompt())
        return Reply("memory", "\n\n".join(pieces))

    def _update(self, turn):
        # Изменять историю разрешено только явным командам в _process.
        fields = turn.model_dump(include=set(TripRequestDelta.model_fields), exclude_none=True)
        fields.pop("reset", None)
        for key, relative in [("travelers_count", turn.travelers_delta), ("budget_rub", turn.budget_delta)]:
            if relative:
                if key not in self.req:
                    self.pending = key
                    return self._retry("Для изменения нужно знать исходное значение.")
                fields[key] = self.req[key] + relative
        if not fields:
            if not self.pending and not self.req:
                return self._advance("trip")
            if turn.route == "trip" and self.selection:
                return self._resume()
            return self._retry("Не понял, какой параметр нужно указать или изменить.")
        # Ошибка в одном поле не теряет остальные явно названные параметры.
        invalid = []
        for key in ("nights", "travelers_count", "budget_rub"):
            try:
                validate_fields({key: fields.get(key)})
            except SlotError as exc:
                invalid.append((key, str(exc)))
                fields.pop(key)
        candidate = apply_delta(deepcopy(self.req), TripRequestDelta(**fields),
                                destinations=self.routes.destinations(), origins=self.routes.origins())
        if not candidate.get("amenities") and "amenities" not in self.req:
            candidate.pop("amenities", None)
        dest = candidate.get("destination")
        origin = candidate.get("origin_city")
        if candidate.pop("unknown_destination", None):
            invalid.insert(0, ("destination", "Для такого направления в базе нет предложений."))
        if fields.get("origin_city") and fields["origin_city"] not in self.routes.origins():
            candidate.pop("origin_city", None)
            invalid.insert(0, ("origin_city", "Такого города вылета нет в базе."))
        elif dest and origin and origin not in self.routes.origins(dest):
            candidate.pop("origin_city")
            invalid.insert(0, ("origin_city", f"В базе нет маршрута {self.routes.origin_name(origin)} → "
                            f"{self.routes.destination_name(dest)}."))
        if candidate != self.req:
            self.previous.append(self.req)
            self.req = candidate
            self.selection = None
        self.topic = ""
        if invalid:
            key = invalid[0][0]
            if key == "origin_city" and dest and len(self.routes.origins(dest)) == 1:
                key = "confirm_origin"
            if self.pending != key:
                self.failures = 0
            self.pending = key
            return self._retry(" ".join(msg for _, msg in invalid))
        note = ""
        if "budget_rub" in fields:
            note = f"Общий бюджет — {fields['budget_rub']:,} ₽.".replace(",", " ")
        return self._advance(turn.route, note)

    async def handle(self, text, extractor, trip_extractor=None, model=None):
        text = text.strip()
        try:
            reply = await self._process(text, extractor, trip_extractor, model)
        except SlotError as exc:
            # Возврат к числовому полю завершает прошлую тему справки.
            self.topic = ""
            self.pending = exc.field
            reply = self._retry(str(exc))
        except ValidationError as exc:
            error = exc.errors()[0]
            key = error["loc"][0] if error["loc"] else None
            if key in {"budget_rub", "nights", "travelers_count"}:
                self.pending = key
            reply = self._retry(EXAMPLES.get(self.pending, "Не удалось разобрать параметры поездки."))
        except Exception as exc:
            logger.warning("Routing failed (%s)", type(exc).__name__)
            reply = Reply("clarification", "Не удалось обработать сообщение. Заявка сохранена. " + self.prompt())
        self.history.append({"user": text[:450], "route": reply.route, "assistant": reply.text[:4000]})
        return reply

    def remember_answer(self, text):
        self.history[-1]["assistant"] = text[:4000]

    async def _process(self, text, extractor, trip_extractor, model):
        offer, self.offer = self.offer, None
        norm = " ".join(text.casefold().replace("ё", "е").split()).rstrip(" .!?")
        if offer:
            choice = yes_no(text)
            if norm == "/apply" or choice is True:
                return self._update(ChatTurn(route="correction", **offer[2]))
            if choice is False:
                return self._resume()
        elif norm == "/apply":
            return Reply("clarification", "Активного предложения нет. " + (self.prompt() or self.summary()))
        command, _, arg = text.partition(" ")
        if command.lower() == "/rules":
            return await self._info(arg.strip() or "Какие темы есть в документах?", model)
        if norm in {"/help", "помощь", "команды", "как пользоваться чатом", "покажи команды"}:
            return Reply("help", HELP)
        if norm == "/status" or STATUS.fullmatch(norm):
            return self._memory("/status")
        if norm in {"/continue", "/options", "подбери", "подберите"} or OPTIONS.fullmatch(norm) or RESUME.fullmatch(norm):
            return self._resume()
        shown = self.selection is not None and not self.pending
        numbers = option_numbers(norm, shown=shown)
        if numbers:
            if not shown:
                return self._resume()
            return Reply("options", self.selection.details(numbers))
        if norm in {"ну", "и", "дальше что", "не понимаю"} or (norm.startswith("/") and norm not in {"/reset", "/undo"}):
            return Reply("help", (self.prompt() or self.summary()) + "\n\n" + HELP)
        if re.fullmatch(r"/reset|(?:начнем|начать|давай|начни) (?:все )?(?:заново|сначала)|сбро(?:сь|сить) (?:заявку|все)", norm):
            return self._reset()
        if re.fullmatch(r"/undo|(?:верни|вернуть|восстанови) (?:предыдущ\w+|прежн\w+) (?:вариант|заявку|параметры)|(?:отмени|отменить|откати) (?:последн\w+ )?(?:правку|изменение|шаг)", norm):
            return self._undo()
        if re.fullmatch(r"(?:повтори|повторите)(?: (?:свой |последний |предыдущий )?(?:ответ|сообщение))?|(?:что|какие) (?:я |мы )?(?:уже )?(?:указал\w*|выбрал\w*|писал\w*|говорил\w*)|"
                        r"(?:ты |вы )?(?:помнишь|помните) (?:мои |наши |предыдущие |прошлые )*(?:запросы|сообщения|заявку|параметры)|"
                        r"(?:я|мы) (?:же )?(?:уже )?(?:сказал\w*|писал\w*|говорил\w*|ответил\w*)|"
                        r"(?:ты|вы) (?:же )?спр(?:ашивал\w*|осил\w*)(?: (?:про |какой |какая )?\w+)?", norm):
            return self._memory(text)
        if re.fullmatch(r"привет(?:ствую)?|здравствуй(?:те)?|добрый (?:день|вечер)|спасибо(?: большое)?|благодарю|пока", norm):
            return self._social(norm)
        if re.fullmatch(r"(?:(?:хочу|можно|давай|давайте) )?(?:закажи|заказать|бронируй|забронируй|забронировать|купи|купить|оформи|оформить)(?: (?:билеты?|поездку|заказ|тур|его|ее|это))?", norm):
            return self._booking()

        if self.pending == "confirm_origin" and (choice := yes_no(text)) is not None:
            if not choice:
                self.previous.append(self.req)
                self.topic = ""
                self.req = {k: v for k, v in self.req.items() if k != "destination"}
                return self._advance("trip", "Тогда выберем другое направление.")
            return self._update(ChatTurn(route="trip", origin_city=self.routes.origins(self.req["destination"])[0]))

        if not self.topic and (hint := check_proposed_value(text, self.pending)):
            return Reply("clarification", hint + " " + self.prompt())
        simple = parse_slot(text, self.pending) or parse_relative(text) or self.routes.parse_city(text, self.pending)
        if simple:
            correction = any(k.endswith("_delta") or ("destination" if k == "destination_code" else k) in self.req for k in simple)
            return self._update(ChatTurn(route="correction" if correction else "trip", **simple))
        if not norm or re.fullmatch(r"[+\-₽\d.,\s]+", norm):
            return self._retry("Уточните, что означает число — бюджет, количество ночей или человек.")

        turn = await classify(text, self, extractor, trip_extractor)
        if turn.route == "review":
            self.topic = ""
            return Reply("review", "Требуется ручная проверка документов и ограничений участников.")
        if turn.route == "memory":
            return self._memory(text)
        if turn.route == "smalltalk":
            return self._social(norm)
        if turn.route == "booking":
            return self._booking(turn)
        if turn.route in {"resume", "options"}:
            return self._resume()
        if turn.route == "help":
            return Reply("help", HELP)
        if turn.route == "clarification":
            return self._retry("Уточните, что хотите узнать или изменить.")
        if turn.route == "info":
            return await self._info(text, model, followup=turn.followup)
        if turn.route == "mixed":
            question = mixed_question(text, turn.question)
            reply = self._update(turn)
            reply.question = question
            self.topic = question[:500]
            return reply
        return self._update(turn)

    async def _info(self, text, model, followup=False):
        previous = self.topic if followup or FOLLOWUP.search(text) else ""
        text = await contextual_question(previous, text, model, pending=self.pending)
        if not text:
            return Reply("clarification", "Уточните, к какому правилу относится вопрос.")
        self.topic = text[:500]
        hint = self.prompt() if self.pending and self.req else ""
        if self.error and self.pending in {"nights", "travelers_count", "budget_rub"}:
            hint = EXAMPLES[self.pending]
        if self.selection and not self.pending:
            hint = "Подборка сохранена. Открыть её снова — /options."
        return Reply("info", text=hint, question=text)

    def _undo(self):
        if not self.previous:
            return Reply("undo", "В этой сессии нет предыдущих изменений. " + self.summary())
        self.req = self.previous.pop()
        self.selection = None
        self.topic = ""
        return self._advance("undo", "Вернул предыдущие параметры. " + self.summary())

    def _social(self, norm):
        if norm.startswith(("спасибо", "благодарю", "пока")):
            return Reply("smalltalk", "Рад помочь! Если нужно, продолжим в этом чате.")
        return Reply("smalltalk", "Здравствуйте! " + (self.prompt() or "Могу подобрать поездку или объяснить правила."))

    def _booking(self, turn=None):
        note = "Я не оформляю бронирования и не принимаю оплату. Могу подобрать варианты. "
        if turn and (turn.destination_code or turn.origin_city):
            reply = self._update(ChatTurn(route="trip", destination_code=turn.destination_code,
                                          origin_city=turn.origin_city))
            if reply.route == "clarification":
                return Reply("booking", note + reply.text)
            return Reply("booking", note + self.summary() + "\n\n" +
                         (self.prompt() or "Для подбора отправьте /continue."))
        return Reply("booking", note + (self.prompt() or self.summary()))
