"""Живой веб-ассистент планировщика на Chainlit.

Понимает свободную речь: поля заявки из каждой реплики извлекает GigaChat
(структурой TripRequestDelta), а не регулярки. Накопленная заявка живёт в сессии,
недостающее переспрашивается по одному. Подбор — search_free_request + select_plan
(то же ядро, без готовой группы из БД).

Запуск (из корня репозитория, .env заполнен):
    .venv-ui\\Scripts\\python -m dotenv -f .env run -- .venv-ui\\Scripts\\chainlit run ui/app.py
"""

import json
import os
import re
from copy import deepcopy
from contextlib import nullcontext
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import chainlit as cl
from travel_agent.agent.observability import (
    chat_turn, end_session, initialize, invoke_llm, record_error, record_response,
)

from travel_agent.agent.crisis import crisis_reply, crisis_state, resume_only
from travel_agent.agent.dialog_context import ReplyValidationError, bind_short_reply, question_clarification
from travel_agent.agent.web_boundaries import (
    TRIP_ACTION, boundary_answer, clarify_local_request, landmark_answer, local_request, local_scope_reply,
)
from travel_agent.agent.web_locale import CITY_EN, english_status, normalized_english, readable_reply, reply_language
from travel_agent.agent.web_rag import WebRules
from travel_agent.agent.web_cards import card_details, fingerprint, referenced_cards
from travel_agent.agent.web_policy import _direct_speech
from travel_agent.agent.web_dialog import HELP, budget_reply, buttons, english_overview, english_summary, navigation, policy_offer

CHAT_LOG = Path(__file__).resolve().parent.parent / ".runtime" / "ui-chat.jsonl"
_web_rules = None


def _action_stamp():
    return json.dumps([fingerprint(cl.user_session.get("req") or {}, cl.user_session.get("last_options") or []),
                       cl.user_session.get("pending"), cl.user_session.get("last_field"),
                       cl.user_session.get("rule_offer")], ensure_ascii=False, sort_keys=True)


def _step(name):
    return cl.Step(name=name) if cl.user_session.get("debug") else nullcontext(SimpleNamespace())


def _chat_log(event: str, **fields) -> None:
    if "error" in fields or event == "invalid_side_answer":
        record_error(event, fields.get("error", "EmptyModelResponse"))
    CHAT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with CHAT_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": event, **fields}, ensure_ascii=False) + "\n")


async def _english_reply(text: str) -> str:
    plain = cl.user_session.get("plain")
    localized = english_status(text)
    if not localized and re.search(r"[А-Яа-яЁё]", text) and plain is not None:
        try:
            result = await invoke_llm(plain, [
                ("system", "Translate this travel assistant reply into English. Preserve all facts, dates, prices, "
                           "hotel names, emojis and limitations. Do not add a recommendation or change the meaning."),
                ("human", text),
            ], purpose="reply.translate")
            translated = readable_reply(result.content)
            if translated and not re.search(r"[А-Яа-яЁё]", translated) and re.findall(r"\d+", text) == re.findall(r"\d+", translated):
                localized = translated
        except Exception as exc:
            _chat_log("locale_error", error=type(exc).__name__)
    if not localized and re.search(r"[А-Яа-яЁё]", text):
        localized = "I couldn't provide a reliable translation of that answer. Could you rephrase what you'd like me to check?"
    if localized and "😔" in text and "😔" not in localized:
        localized = "😔 " + localized.lstrip("🙏 ")
    return localized or text


async def _send(text: str, elements=None) -> None:
    extra_question = cl.user_session.get('turn_rule_question')
    cl.user_session.set('turn_rule_question',None)
    if extra_question:
        text += '\n\n' + await _answer_side(extra_question,cl.user_session.get('req') or {})
    notice = cl.user_session.get("turn_notice")
    cl.user_session.set("turn_notice", None)
    if notice:
        if cl.user_session.get('reply_language') == 'en':
            notice = await _english_reply(notice)
        text = notice + "\n\n" + text
    req = cl.user_session.get("req") or {}
    previous = cl.user_session.get("turn_req_before")
    if previous is not None and previous != req:
        history = cl.user_session.get("request_history") or []
        cl.user_session.set("request_history", [*history[-7:], deepcopy(previous)])
        cl.user_session.set("turn_req_before", deepcopy(req))
    record_response(text)
    sources = cl.user_session.get("rule_elements") or []
    cl.user_session.set("rule_elements", None)
    offer = cl.user_session.get("rule_offer")
    if offer and offer['stamp'] != fingerprint(req, cl.user_session.get("last_options") or []):
        cl.user_session.set("rule_offer", None)
        cl.user_session.set("cancel_filter", None)
        offer = None
    choices = [] if cl.user_session.get("crisis") else buttons(req, cl.user_session.get("last_options") or [],
        cl.user_session.get("pending"), cl.user_session.get("last_field"), offer)
    if cl.user_session.get('reply_language') == 'en':
        labels = {'Продолжить подбор':'Continue planning','Моя заявка':'My request','Правила':'Rules','Помощь':'Help',
                  'С багажом':'Checked baggage','Ручная кладь':'Carry-on only','С ребёнком':'With a child','Без детей':'No children',
                  'Туда и обратно':'Round trip','В одну сторону':'One way','Только отель':'Hotel only','Оставить бюджет':'Keep current budget',
                  'Оставить фильтр как есть':'Keep current filters','С бесплатной отменой отеля':'Free hotel cancellation',
                  'С завтраком':'Breakfast','Без пересадок':'Direct flights','Семейный номер':'Family room','У пляжа':'Near the beach'}
        choices = [(labels.get(label,re.sub(r'^Вариант ', 'Option ',re.sub(r'^Установить (\d+) ₽$',r'Set budget to \1 RUB',label))),reply) for label,reply in choices]
    stamp = _action_stamp()
    cl.user_session.set("action_replies", [reply for _,reply in choices])
    actions = [cl.Action(name="dialog_action", payload={"stamp":stamp,"reply":reply}, label=label)
               for label,reply in choices]
    await cl.Message(content=text, elements=elements or sources, actions=actions).send()


async def _reply(text: str, *, outcome: str | None = None, prefix: str = "") -> None:
    if cl.user_session.get("reply_language") == "en":
        lead = await _english_reply(prefix.strip()) + "\n\n" if prefix else ""
        await _send(lead + await _english_reply(text))
        return
    text = prefix + text
    plain = cl.user_session.get("plain")
    if outcome and plain is not None:
        try:
            response = await invoke_llm(plain, [
                ("system", "Напиши только короткую связку перед уже готовым ответом турагента. "
                 "Одна разговорная фраза длиной до восьми слов. Без подробностей, чисел, цен, "
                 "условий, обещаний и вопросов. Например: «Вот что получилось после пересчёта.»"),
                ("human", f"Готовый результат: {outcome}. Дай только вступительную фразу."),
            ], purpose="reply.introduction")
            intro = response.content.strip() if isinstance(response.content, str) else ""
            if 1 <= len(intro.split()) <= 8 and re.fullmatch(r"[А-Яа-яЁё ,.!]+", intro):
                text = intro + "\n\n" + text
        except Exception as exc:
            _chat_log("intro_error", error=type(exc).__name__)
    await _send(text)

from travel_agent.agent.rules import (
    TOUR_PREMIUM_MAX, baggage_compromise, hotel_violations, merge_constraints, _hotel_label,
)
from travel_agent.agent.options import build_hotel_options, build_options, min_feasible_total, upgrade_hints
from travel_agent.agent.schemas import Constraints
from travel_agent.agent.trip_request import (
    BUDGET_REFUSAL, DESTINATIONS, MONTHS, ORIGINS, ORIGINS_GEN, EXTRACT_PROMPT, MONEY, TRIP_RESET,
    TripRequestDelta, apply_delta, hotel_change_intent, money_amount, nights_word, recover_missing_trip_fields,
)
from travel_agent.agent.web_answers import catalog_answer, flight_filter_reason, hotel_filter_reason, mentioned_destinations

TRIP_RECALL = re.compile(
    r"\b(?:(?:я\s+)?уже\s+(?:писал\w*|сказал\w*|указал\w*|сообщил\w*|дал\w*|говорил\w*)|"
    r"(?:выше|в первом сообщении)\b.{0,28}\b(?:запрос|писал\w*|сказал\w*|указал\w*|сообщил\w*|дал\w*)|"
    r"(?:посмотри|возьми)\s+(?:из сообщения\s+)?выше|i already (?:said|told|gave|wrote))\b",
)



def _package_policy(text: str) -> str | None:
    query = text.casefold()
    if not (re.search(r"\bпакет\w*\b", query)
            and re.search(r"приоритет|порог|надбавк|процент|%|раздельно \d|базовая цена", query)):
        return None
    limit = round(100 * TOUR_PREMIUM_MAX)
    answer = ("Пакет с перелётом, отелем и трансфером получает приоритет по цене при выполнении условий "
              f"поездки и надбавке к раздельной покупке не более {limit}% включительно.")
    percentages = dict.fromkeys(Decimal(n.replace(",", ".")) for n in re.findall(
        r"(\d+(?:[,.]\d+)?)\s*(?:%|процент\w*)", query,
    ))
    for percent in percentages:
        answer += f" При надбавке {percent:f}%: {'порог соблюдён' if percent <= limit else 'приоритета нет'}."
    prices = [match for match in MONEY.finditer(query) if match["currency"] in {"₽", "рублей", "руб", "рубля"}]
    role = re.search(r"\b(?:раздельно|раздельн\w* покупк\w*|базовая цена)\b", query)
    base = next((match for match in prices if role and 0 <= match.start() - role.end() < 45), None)
    if base and (base_price := money_amount(base)) > 0:
        for price in dict.fromkeys(money_amount(match) for match in prices if match != base):
            premium = Decimal(100 * (price - base_price)) / base_price
            passes = premium <= limit
            display = f"{premium:.6f}".rstrip("0").rstrip(".")
            answer += f" Пакет за {price} ₽ {'проходит' if passes else 'не проходит'} порог. Надбавка {display}%."
    return answer + " Источник: «Правила подбора пакетных туров», раздел «Когда предлагать тур», пункт 1."


async def _answer_side(question: str, req: dict) -> str:
    global _web_rules
    cl.user_session.set("last_rule_verified", False)
    cl.user_session.set("rule_offer", None)
    cl.user_session.set("cancel_filter", None)
    plain = cl.user_session.get("plain")
    if plain is None:
        return "🙏 Не могу ответить без подключения к модели."
    try:
        if _web_rules is None:
            _web_rules = WebRules()
        rule_question = english_overview(question) or question
        previous = cl.user_session.get('rule_topic')
        followup = bool(previous and re.match(r'\s*(?:(?:а|и) )?(?:если\b|без него|для них|в таком случае|what if|and if)',question,re.I))
        if followup:
            contextual = await invoke_llm(plain,[('system','Восстанови самостоятельный вопрос о правилах поездки из двух реплик. Сохрани тему, все условия, отрицания и числа последней реплики. Не отвечай, не добавляй факты. Только полный вопрос.'),
                ('human',f'Предыдущий вопрос: {previous}\nНовая реплика: {question}')],purpose='rules.context')
            expanded = readable_reply(contextual.content)
            if expanded and all(n in re.findall(r'\d+',expanded) for n in re.findall(r'\d+',question)):
                rule_question = expanded
        cl.user_session.set('rule_topic',rule_question[:500])
        if cl.user_session.get("reply_language") == "en" and not english_overview(question):
            translated = await invoke_llm(plain, [
                ("system", "Переведи вопрос на русский для поиска по правилам поездок. Сформулируй прямой вопрос "
                           "о действии или условии, убрав вводные обороты вроде «что говорит ваше правило». "
                           "Используй подходящие термины документов: визовый риск, ручная проверка, ручная кладь, "
                           "багаж, длинная пересадка, бесплатная отмена. Визовая неопределённость означает визовый риск. "
                           "Сохрани предмет, условия, отрицания и числа. Не добавляй факты. "
                           "Верни только вопрос. Не отвечай на него."),
                ("human", rule_question),
            ], purpose="rules.query.translate")
            rule_question = readable_reply(translated.content)
            if not rule_question or re.findall(r"\d+", question) != re.findall(r"\d+", rule_question):
                raise ValueError("Invalid query translation")
        answer, status, spent = await _web_rules.answer(
            rule_question, plain.bind(temperature=0.01, max_tokens=384), cl.user_session.get("rag_spent_tokens") or 0,
        )
        cl.user_session.set("rag_spent_tokens", spent)
        if status != "no_answer":
            if followup and status == 'verified' and not re.search(r'\d',question):
                from travel_agent.agent.web_policy import followup_context
                answer = followup_context(answer,_web_rules.search.entries)
            cl.user_session.set("last_rule_verified", status == "verified")
            text = "\n".join("• " + _direct_speech(line) for line in answer.decision_rationale.splitlines() if line.strip())
            for code, label in {"visa_check": "необходимость проверки визы", "escalation": "ручная проверка",
                                "info": "справочный ответ", "recommendation": "подбор варианта",
                                "clarification": "уточнение", "rejection": "отказ"}.items():
                text = text.replace(f"`{code}`", label)
            elements = []
            root = Path(__file__).resolve().parents[1]
            for i, ref in enumerate(answer.rule_refs, 1):
                path = (root / ref.source).resolve()
                if path.parent == (root / "data/documents").resolve() and path.is_file():
                    name = f"source_{i}.md" if cl.user_session.get("reply_language") == "en" else ref.section
                    from travel_agent.agent.web_policy import source_section
                    elements.append(cl.Text(name=name, content=source_section(path.read_text(encoding="utf-8"), ref.section), display="side"))
            cl.user_session.set("rule_elements", elements)
            refs = "\n".join(f"[{i}] " + (f"source_{i}.md · {ref.section}" if cl.user_session.get("reply_language") == "en" else ref.section)
                             for i, ref in enumerate(answer.rule_refs, 1))
            text += "\n\nИсточники:\n" + refs if refs else ""
            offer = policy_offer(rule_question, answer, req) if status == "verified" else None
            if offer:
                offer['stamp'] = fingerprint(req, cl.user_session.get("last_options") or [])
                cl.user_session.set("rule_offer", offer)
                if 'free_cancellation' in offer['delta']:
                    cl.user_session.set("cancel_filter", offer['stamp'])
                text += f"\n\nОставить для подбора только {offer['description']}? Подтвердите кнопкой или ответом «да»."
            return text
    except Exception as exc:
        _chat_log("rag_answer_error", error=type(exc).__name__)
        return "Сейчас не удалось проверить правила по документам. Попробуйте задать вопрос ещё раз."
    complete = all(req.get(k) for k in ("destination", "nights", "travelers_count", "budget_rub"))
    facts = [
        "Текущая заявка: " + (_summary(req) if complete else "ещё не собрана"),
    ]
    dest = req.get("destination")
    if not dest:
        q = normalized_english(question).casefold()
        for code, name in DESTINATIONS.items():
            if name.casefold() in q:
                dest = code
                break
    if dest:
        try:
            need_flight = req.get("flight_needed") is not False
            search = search_free_request(
                destination=dest, origin_city=req.get("origin_city") or "Moscow",
                nights=req.get("nights") or 1, travelers_count=req.get("travelers_count") or 1,
                budget_rub=req.get("budget_rub") or 10**9, flight_needed=need_flight,
            )
            facts.append("Отели направления: " + "; ".join(
                f"{h.get('name') or h['hotel_id']} {h['stars']}*, {h['price_per_night_rub']} ₽ за ночь"
                for h in search["hotels"]))
            if need_flight:
                facts.append("Рейсы направления: " + "; ".join(
                    f"{f['airline']} {f['departure_time']}→{f['arrival_time']}, {f['price_rub']} ₽ по тарифу, "
                    + ("багаж включён" if f["baggage_included"] else "только ручная кладь")
                    for f in search["flights"]))
            if complete:
                merged = merge_constraints(search, _constraints(req))
                options = (build_options(search, merged, tour_requested=bool(req.get("tour_requested")))
                           if need_flight else build_hotel_options(search, merged))
                people = req["travelers_count"]
                for o in options:
                    detail = (_package_comparison(o) if o.tour_id else
                              f"Перелёт {o.flight_total} ₽ и отель {o.hotel_total} ₽ за всех.")
                    facts.append(
                        f"Вариант {o.label}: всего {o.total} ₽, на человека {round(o.total / people)} ₽. {detail}"
                    )
        except ValueError:
            pass
    system = (
        "Ты подборщик поездок. Отвечай кратко и дружелюбно, обычными фразами без служебных меток. "
        + ("Ответь по-английски. " if cl.user_session.get("reply_language") == "en" else "Ответь по-русски. ")
        + "Отвечай ТОЛЬКО по данным каталога и текущей заявки ниже. Правила документов уже проверены отдельным поиском, "
        "подтверждённого ответа в них нет. Не придумывай правила, цены, рейсы и отели. Если вопрос не относится к данным "
        "каталога или заявки, верни ровно NO_ANSWER. Раздельные тарифы нельзя выдавать за доли цены пакета. "
        "У тебя нет карты, расписания местного транспорта, прогноза и доступа к уведомлениям. "
        "Если вопрос об этом или ответа в контексте нет, назови конкретное ограничение. Не запрашивай параметры тура "
        "в ответ на справочный вопрос. Доступные направления каталога: " + ", ".join(DESTINATIONS.values()) + ". "
        "Контекст:\n" + "\n\n".join(facts)
    )
    try:
        answer = await invoke_llm(plain, [("system", system), ("human", question)], purpose="rules.answer")
        if content := readable_reply(answer.content):
            if "NO_ANSWER" in content:
                return "В документах нет достаточных сведений для ответа на этот вопрос."
            return content
        _chat_log("invalid_side_answer")
    except Exception as exc:
        _chat_log("side_answer_error", error=type(exc).__name__)
    return ("I couldn't verify that from the travel catalog. What detail would you like me to check?"
            if cl.user_session.get("reply_language") == "en" else
            "У меня нет подтверждённых данных по этому вопросу. Что именно нужно уточнить по каталогу?")
from travel_agent.db.tools import flight_origins, search_free_request


async def _card_turn(text, req, options):
    language = cl.user_session.get("reply_language") or "ru"
    query = text.casefold().strip().rstrip(".!?")
    stamp = fingerprint(req, options)
    offer = cl.user_session.get("rule_offer")
    proposal = offer.get('stamp') if offer else None
    yes = query in {"да", "давай", "согласен", "yes", "apply", "/apply"}
    no = query in {"нет", "оставь как есть", "no"}
    if proposal and re.match(r"(?:да|yes)\b", query) and re.search(r"\b(?:если|if|provided)\b", query):
        await _reply("Сохраню текущий потолок бюджета. Сам фильтр бесплатный, но подходящий отель может стоить дороже "
                     "нынешнего. Применить фильтр в пределах текущего бюджета? Ответьте «да» или «нет».")
        return "handled"
    if proposal and (query in {'/apply','/decline-filter'} or (yes or no) and not cl.user_session.get('pending')):
        cl.user_session.set("cancel_filter", None)
        cl.user_session.set("rule_offer", None)
        if proposal != stamp:
            await _reply("Подборка уже изменилась. Фильтр не применял; уточните актуальные условия.")
            return "handled"
        if no or query == '/decline-filter':
            await _reply("Оставил заявку и подборку без изменений.")
            return "handled"
        return offer['delta']
    command = navigation(text)
    if command == '/help' or query.startswith('/debug'):
        if query.startswith('/debug'):
            cl.user_session.set('debug', True if query == '/debug on' else False if query == '/debug off' else not cl.user_session.get('debug'))
        await _reply(HELP)
        return 'handled'
    if command in {'/reset','/undo'}:
        history = cl.user_session.get('request_history') or []
        if command == '/undo' and not history:
            await _reply('В этом чате пока нет изменений для отмены.')
            return 'handled'
        restored = history.pop() if command == '/undo' else {}
        cl.user_session.set('req', restored)
        cl.user_session.set('turn_req_before', deepcopy(restored))
        cl.user_session.set('request_history', history if command == '/undo' else [])
        for key in ('last_options','last_question','last_field','pending','selected_card','rule_offer','cancel_filter',
                    'comparison','trip_inputs','last_change','hotel_change_explanation','rule_topic','solo_minor'):
            cl.user_session.set(key, None)
        await _reply(('Вернул предыдущие параметры. ' if command == '/undo' else 'Начинаем новую заявку. ') +
                     (_summary(restored) + '\n\n' if restored else '') + (_next_question(restored) or ('Для пересчёта нажмите «Продолжить подбор».',()))[0])
        return 'handled'
    if query == "/rules":
        paths = sorted((Path(__file__).resolve().parents[1] / "data/documents").glob("*.md"))
        elements = [cl.Text(name=p.stem, content=p.read_text(encoding="utf-8"), display="side") for p in paths]
        await _send("Документы: " + ", ".join(e.name for e in elements), elements)
        return "handled"
    if command == "/status":
        await _send(english_summary(req)) if language == 'en' else await _reply(_summary(req) if req else "Параметры поездки ещё не заданы.")
        return "handled"
    if command == '/continue':
        pending = cl.user_session.get('pending')
        next_question = _next_question(req)
        if pending or next_question:
            question,fields = ((cl.user_session.get('last_question'),cl.user_session.get('last_field')) if pending else next_question)
            cl.user_session.set('last_question',question)
            cl.user_session.set('last_field',fields)
            await _reply((_summary(req) + '\n\n' if req else '') + question)
            return 'handled'
        if not options:
            return 'search'
        body = (_english_plan(req, options) if language == "en" else _format_options(options, [], req)) if options else "Подборки пока нет. Сначала подберём поездку."
        await _reply(body)
        return "handled"
    numbers = referenced_cards(text, shown=bool(options))
    cancellation = bool(re.search(r"отмен\w*|возврат\w*|cancell\w*|refund\w*", query))
    information = bool(re.search(r"\?|\b(?:каки\w*|условия|ограничения|можно|как|what|can|when)\b", text, re.I))
    edits = bool(re.search(r"\b(?:оставь|подбери|измени\w*|поменя\w*|увелич\w*|уменьш\w*|сниз\w*|подним\w*|повыс\w*|сократ\w*|убери|добав\w*|только возврат\w*|filter)\b", query))
    if cancellation and information and not edits:
        answer = await _answer_side(text.removeprefix("/rules "), req)
        if language == "en":
            answer = await _english_reply(answer)
        selected = cl.user_session.get("selected_card")
        if not numbers and selected and selected[0] == stamp:
            numbers = [selected[1]]
        if numbers:
            answer += "\n\n" + card_details(options, numbers, _package_comparison, language)
        await _reply(answer)
        return "handled"
    if numbers:
        if len(numbers) == 1 and 1 <= numbers[0] <= len(options):
            cl.user_session.set("selected_card", (stamp, numbers[0]))
        await _reply(card_details(options, numbers, _package_comparison, language))
        return "handled"
    if query.startswith("/rules "):
        await _reply(await _answer_side(text[7:], req))
        return "handled"
    cl.user_session.set("cancel_filter", None)
    cl.user_session.set("rule_offer", None)
    return None


def _make_extractor():
    credentials = os.environ.get("GIGACHAT_CREDENTIALS", "").strip()
    if not credentials:
        return None
    from langchain_gigachat import GigaChat

    model = GigaChat(
        credentials=credentials,
        model=os.environ.get("GIGACHAT_MODEL") or "GigaChat-2",
        ca_bundle_file=os.environ.get("GIGACHAT_CA_BUNDLE_FILE") or None,
        temperature=0.0,
        timeout=30,
    )
    return model.with_structured_output(TripRequestDelta, include_raw=True)


async def _extract(text: str, req: dict, question: str | None, *, compare: bool = False, fields=None) -> TripRequestDelta | None:
    if not compare and (bound := bind_short_reply(text, fields)) is not None:
        apply_delta(req, bound)
        return bound
    extractor = cl.user_session.get("extractor")
    if extractor is None:
        return None
    focus = "" if req.get("destination") else " Если это название города — верни его код."
    context = f"\nУже записанная заявка для контекста: {json.dumps(req, ensure_ascii=False)}." if req else ""
    if question:
        context += f"\nПоследний вопрос агента: {question} Относи к нему только короткий ответ по смыслу."
    today = f"\nСегодня {date.today().isoformat()}. Относительные даты («завтра», «через неделю», «с понедельника») считай от неё."
    failure = None
    try:
        result = await invoke_llm(extractor, [
            ("system", EXTRACT_PROMPT + focus + context + today),
            ("human", text),
        ], purpose="request.extract")
        delta = result["parsed"] or TripRequestDelta()
        failure = result["parsing_error"]
    except Exception as exc:
        delta = TripRequestDelta()
        failure = exc
    if failure:
        record_error("extract_request", failure)
    hotel_change = hotel_change_intent(text)
    if delta.local_scope:
        if not (TRIP_ACTION.search(text) or hotel_change):
            return delta
        delta.local_scope = None
    if question and "сколько гостиничных номеров" in question.casefold() and re.fullmatch(r"\s*\d+[.!]?\s*", text):
        text = f"{re.search(r'\d+', text)[0]} номеров"
    if question and "сколько человек поедет" in question.casefold() and re.fullmatch(r"\s*\d+[.!]?\s*", text):
        text = f"Нас {re.search(r'\d+', text)[0]}"
    if question and "с вами едет ребёнок" in question.casefold():
        if re.fullmatch(r"\s*(?:да|ага|yes)[.!\s]*", text, re.I):
            text = "С ребёнком"
        elif re.fullmatch(r"\s*(?:нет|no)[.!\s]*", text, re.I):
            text = "Без детей"
    normalized = normalized_english(text) if re.search(r"[A-Za-z]", text) else text
    if not compare and delta.side_question and "?" in text and not (
        TRIP_RESET.search(text.casefold()) or TRIP_ACTION.search(text)
        or re.search(r"\b(?:теперь|вместо|давай|измени\w*|поменя\w*)\b", text, re.I)
    ) and not (
        delta.why_price or delta.package_price or delta.visa_risk or delta.hotel_change or hotel_change
    ):
        explicit_change = any(value is not None for key, value in delta.model_dump().items()
                              if key not in {"side_question", "destination_code", "capabilities", "confirm"})
        intent = deepcopy(delta)
        candidate = deepcopy(req)
        apply_delta(candidate, intent, text=normalized)
        if candidate != req and explicit_change:
            embedded = re.findall(r'[^.!?]+\?',text)
            if embedded:
                cl.user_session.set('turn_rule_question',embedded[-1].strip())
            delta.side_question = None
        else:
            return TripRequestDelta(side_question=text)
    apply_delta(req, delta, text=normalized)
    if not delta.model_dump(exclude_none=True) and failure:
        raise failure
    return delta


def _next_question(req: dict, *, compact: bool = False) -> tuple[str, tuple[str, ...]] | None:
    if req.get("unknown_destination") and not req.get("destination"):
        return ("😔 По этому направлению у меня пока нет данных. "
                "Доступные направления: " + ", ".join(sorted(DESTINATIONS.values())) +
                ". Выберите одно из них."), ("destination_code",)
    if not req.get("destination"):
        return ("🌍 Куда хотите поехать? Доступные направления: "
                + ", ".join(sorted(DESTINATIONS.values())) + "."), ("destination_code",)
    need_flight = req.get("flight_needed") is not False
    if need_flight and not req.get("origin_city"):
        origins = flight_origins(req["destination"])
        cities = ", ".join(ORIGINS_GEN.get(origin, origin) for origin in origins)
        detail = f" На этом направлении в каталоге есть рейсы из {cities}." if cities else ""
        return "🛫 Из какого города вылет?" + detail, ("origin_city",)
    round_trip = ("🎫 Нужен билет туда-обратно или в одну сторону? Если едете без перелёта, так и скажите.",
                  ("round_trip", "flight_needed"))
    start_date = ("📅 С какого числа поедете?", ("start_date", "end_date"))
    with_child = ("🧸 С вами едет ребёнок?", ("with_child",))
    baggage = ("🧳 Багаж нужен или достаточно ручной клади?", ("baggage_required",))
    if req.get("end_date") and req.get("nights") is not None and req["nights"] <= 0:
        return "📅 Дата выезда должна быть позже даты заезда. Назовите правильные даты.", ("start_date", "end_date")
    needs_round_trip = need_flight and "round_trip" not in req
    needs_child = req.get("travelers_count", 0) > 1 and "with_child" not in req
    needs_baggage = need_flight and "baggage_required" not in req
    if compact and all(req.get(key) for key in ("nights", "travelers_count", "budget_rub")):
        questions = [item for needed, item in (
            (not req.get("start_date"), start_date), (needs_round_trip, round_trip),
            (needs_child, with_child), (needs_baggage, baggage),
        ) if needed]
        if len(questions) > 1:
            return "\n".join(item[0] for item in questions), tuple(field for _, fields in questions for field in fields)
    if needs_round_trip:
        return round_trip
    if not req.get("nights"):
        return "🌙 На сколько ночей планируете поездку?", ("nights",)
    if not req.get("start_date"):
        return start_date
    if not req.get("travelers_count"):
        return "👥 Сколько человек поедет?", ("travelers_count",)
    if needs_child:
        return with_child
    if req["travelers_count"] > 2 and not req.get("with_child") and not req.get("rooms_count"):
        return "🏨 Сколько гостиничных номеров нужно для группы?", ("rooms_count",)
    if not req.get("budget_rub"):
        return "💰 Какой бюджет на поездку (в рублях)?", ("budget_rub", "budget_currency")
    if needs_baggage:
        return baggage
    return None


async def _reply_unavailable_origin(req: dict, origins: list[str], *, prefix: str = "", hotel_change: bool = False) -> None:
    origin = req.get("origin_city") or req.get("origin_named")
    departure = f"из {ORIGINS_GEN[origin]}" if origin in ORIGINS_GEN else f"из города «{origin}»"
    city = DESTINATIONS[req["destination"]]
    head = "😔 Поменять отель не получится. " if hotel_change else ""
    why = head + f"В каталоге нет рейсов {departure} в {city}."
    alternatives = tuple(item for item in origins if item in ORIGINS)
    if len(alternatives) == 1:
        source = ORIGINS_GEN[alternatives[0]]
        question = f"{why} Есть рейсы из {source}. Изменить вылет на рейс из {source}?"
    elif alternatives:
        cities = ", ".join(ORIGINS[item] for item in alternatives)
        question = f"{why} Доступные города вылета — {cities}. Какой выбрать?"
    else:
        question = f"{why} Могу проверить только отели, если добираетесь сами."
    cl.user_session.set("pending", ("switch_origin", alternatives) if alternatives else None)
    cl.user_session.set("last_question", question)
    cl.user_session.set("last_field", ("origin_city", "flight_needed"))
    cl.user_session.set("last_options", [])
    await _reply(question, prefix=prefix)


def _summary(req: dict) -> str:
    labels = {"pool_required": "бассейн", "sauna_required": "сауна", "air_conditioning_required": "кондиционер",
              "parking_required": "парковка", "beach_required": "у моря", "family_room_required": "семейный номер",
              "breakfast_required": "завтрак", "direct_only": "прямой рейс", "free_cancellation_required": "бесплатная отмена"}
    extra = [labels[field] for field in req.get("amenities", {}) if field in labels]
    parts = []
    if destination := req.get("destination"):
        parts.append(DESTINATIONS.get(destination, destination))
    if nights := req.get("nights"):
        parts.append(f"{nights} {nights_word(nights)}")
    if start := req.get("start_date"):
        end = req.get("end_date")
        parts.append(f"с {start} по {end}" if end else f"с {start}")
    if people := req.get("travelers_count"):
        parts.append(f"{people} чел.")
    if budget := req.get("budget_rub"):
        parts.append(f"бюджет {budget} ₽")
    if req.get("flight_needed") is False:
        parts.append("только отель")
    else:
        if origin := req.get("origin_city"):
            parts.append(f"из {ORIGINS_GEN.get(origin, origin)}")
        if "round_trip" in req:
            parts.append("туда-обратно" if req["round_trip"] else "в одну сторону")
        if "baggage_required" in req or req.get("with_child"):
            parts.append("с багажом" if _constraints(req).baggage_required else "ручная кладь")
    if extra:
        parts.append(f"удобства: {', '.join(extra)}")
    return ", ".join(parts)


def _constraints(req: dict) -> Constraints:
    fields = dict(req.get("amenities", {}))
    fields["min_stars"] = req.get("min_stars", 0)
    fields["quiet_hotel"] = req.get("quiet_hotel", False)
    if req.get("baggage_required") or req.get("with_child"):
        fields["baggage_required"] = True
    if req.get("with_child"):
        fields["with_child"] = True
        fields["no_night_arrival"] = True
        fields["family_room_required"] = True
    if req.get("no_night_arrival"):
        fields["no_night_arrival"] = True
    if req.get("no_early_departure"):
        fields["no_early_departure"] = True
    if req.get("short_layover"):
        fields["max_layover_hours"] = 2.0
    return Constraints(**fields)


def _with_hotels(search: dict, hotels: list[dict]) -> dict:
    allowed = {hotel["hotel_id"] for hotel in hotels}
    return {
        **search,
        "hotels": hotels,
        "trip_options": [option for option in search["trip_options"] if option["hotel_id"] in allowed],
        "tours": [tour for tour in search["tours"] if tour["hotel_id"] in allowed],
    }


def _priced_search(req: dict, need_flight: bool) -> dict:
    search = search_free_request(
        destination=req["destination"], origin_city=req.get("origin_city") or "Moscow",
        nights=req["nights"], travelers_count=req["travelers_count"], budget_rub=req["budget_rub"],
        flight_needed=need_flight, rooms_count=req.get("rooms_count", 1),
    )
    if req.get("quiet_hotel"):
        catalog = search["hotels"]
        hotels = [h for h in catalog if re.search(r"\bтих\w*|\bспокойн\w*", h["notes"], re.I)]
        search = _with_hotels(search, hotels)
        search["catalog_hotels"] = catalog
    return search


def _compare(req: dict, cities: list[str], periods: list[tuple] | None = None) -> str:
    if not all(req.get(k) for k in ("nights", "start_date", "travelers_count", "budget_rub")) and not periods:
        return "Для сравнения назовите общие даты, состав и бюджет. Текущую заявку пока оставил прежней."
    if not cities or not req.get("travelers_count") or not req.get("budget_rub"):
        return "Чтобы сравнить, уточните город, сколько гостей и какой общий бюджет."
    need_flight = req.get("flight_needed") is not False
    totals = []
    for city in cities:
        for label, nights in periods or [(DESTINATIONS[city], req["nights"])]:
            request = {**req, "destination": city, "nights": nights}
            result = _priced_search(request, need_flight)
            total = min_feasible_total(result, _constraints(request), flight_needed=need_flight)
            if total is not None:
                totals.append((label, total))
    if len(totals) < 2:
        return "По каталогу не набралось двух сопоставимых вариантов. Уточните маршрут или условия."
    text = "Минимум по каталогу за всех. " + ". ".join(f"{label} — {total} ₽" for label, total in totals) + "."
    cheaper, more = sorted(totals, key=lambda x: x[1])[:2]
    if more[1] > cheaper[1]:
        text += f" {cheaper[0]} дешевле на {more[1] - cheaper[1]} ₽."
    return text


def _why(option, options: list, budget: int) -> str:
    """Короткое честное объяснение, чем вариант хорош, со сравнением — без рекламы."""
    if option.label == "Экономный":
        return f"дешевле остальных, экономит деньги при тех же датах"
    if option.label == "Пакетный тур":
        cheapest_sep = min((o.total for o in options if o.label != "Пакетный тур"), default=option.total)
        if option.total < cheapest_sep:
            return f"выгоднее раздельной сборки на {cheapest_sep - option.total} ₽"
        return "перелёт и отель по единому тарифу"
    if option.label == "Отель дороже":
        return "цена за ночь выше, чем у предыдущего отеля, и поездка укладывается в бюджет"
    if option.label == "Лучшее под бюджет":
        return (f"отель выше классом ({option.hotel['stars']}*, рейтинг {option.hotel['rating']}), "
                f"укладывается в бюджет с запасом {budget - option.total} ₽")
    return "подходит под заданные условия"


def _package_comparison(option) -> str:
    included = "перелёт, отель и трансфер" if option.includes_transfer else "перелёт и отель"
    separate = option.flight_total + option.hotel_total
    premium = (option.total-separate)/separate if separate else None
    detail = (f" Доплата за пакет — {option.total-separate} ₽, или {100*premium:.1f}%. "
              f"Порог {100*TOUR_PREMIUM_MAX:g}% {'соблюдён' if premium <= TOUR_PREMIUM_MAX else 'превышен'}." if premium is not None else '')
    return (
        f"В пакет входят {included}. В каталоге указана только общая цена пакета. "
        f"При раздельной покупке эти перелёт и отель стоят {separate} ₽ за всех." + detail
    )


def _format_options(options: list, hints: list[str], req: dict) -> str:
    if not options:
        return ("😔 Под эти условия варианта нет. Можно поднять бюджет, сократить ночи "
                "или смягчить требования — скажите, что поменять, и пересоберу 🔄")
    budget = req["budget_rub"]
    people = req["travelers_count"]
    lines = [f"Варианты в пределах бюджета {budget} ₽:\n"]
    for i, o in enumerate(options, 1):
        title = o.tour_note if o.tour_id else f"«{_hotel_label(o.hotel)}» {o.hotel['stars']}*"
        per_person = round(o.total / people)
        lines.append(f"**{i}. {o.label} — {o.total} ₽ за всех, {per_person} ₽ на человека**  ·  {title}")
        if o.flight:
            day = " (+1 день)" if o.flight.get("arrival_day_offset") else ""
            kind = "прямой" if o.flight.get("is_direct") else "с пересадкой"
            bag = "багаж включён" if o.flight["baggage_included"] else "ручная кладь"
            flight_price = "" if o.tour_id else f" — {o.flight_total} ₽"
            lines.append(
                f"   🛫 {o.flight['airline']}: вылет {o.flight['departure_time']} → "
                f"прилёт {o.flight['arrival_time']}{day}, {kind}, {bag}{flight_price}"
            )
        hotel_price = "" if o.tour_id else f" {o.hotel_total} ₽"
        rooms = o.hotel.get("rooms_count", 1)
        room_detail = f" · {o.hotel['price_per_night_rub']} ₽ × {req['nights']} ноч. × {rooms} ном." if rooms > 1 else ""
        hotel_features = [feature for feature in o.features if feature not in {"с багажом", "ручная кладь", "прямой", "с пересадкой"}]
        lines.append(f"   🏨 Отель{hotel_price} за {req['nights']} {nights_word(req['nights'])}: "
                     f"{', '.join(hotel_features)}{room_detail}")
        if o.tour_id:
            lines.append("   💰 " + _package_comparison(o))
        elif o.flight:
            lines.append(f"   👤 На человека: перелёт {round(o.flight_total / people)} ₽ "
                         f"+ отель {round(o.hotel_total / people)} ₽")
        else:
            lines.append(f"   👤 На человека: отель {round(o.hotel_total / people)} ₽")
        lines.append(f"   _почему_: {_why(o, options, budget)}\n")
    if hints:
        lines.append("Можно изменить: " + "; ".join(hints) + ".")
    if req.get("rooms_count", 1) > 1:
        lines.append("Расчёт на указанное число номеров. Учебный каталог не подтверждает наличие и вместимость номеров на даты.")
    return "\n".join(lines)


def _english_plan(req: dict, options: list) -> str:
    city = CITY_EN[req["destination"]]
    guests = req["travelers_count"]
    origin = req.get("origin_city", "").replace("St Petersburg", "Saint Petersburg")
    route = "hotel only" if req.get("flight_needed") is False else f"from {origin}, " + ('round trip' if req.get('round_trip') else 'one way')
    rows = [f"**Trip:** {city}, {req['start_date']} to {req['end_date']}, {guests} travellers, "
            f"{route}. Total budget {req['budget_rub']} RUB."]
    for i, option in enumerate(options, 1):
        title = _hotel_label(option.hotel)
        f = option.flight
        label = "Package" if option.tour_id else "Cheapest" if i == 1 else "Alternative"
        rows.append(f"**{i}. {label} · {option.total} RUB total, {round(option.total / guests)} RUB per person** · {title}")
        if option.tour_id:
            transfer = ", hotel and transfer" if option.includes_transfer else " and hotel"
            rows.append(f"Package includes flights{transfer}. The same flight and hotel separately cost "
                        f"{option.flight_total + option.hotel_total} RUB total.")
        elif f:
            baggage = "checked baggage included" if f["baggage_included"] else "hand luggage only"
            rows.append(f"{f['airline']} {f['departure_time']} to {f['arrival_time']}, {baggage} · "
                        f"Flight {option.flight_total} RUB + hotel {option.hotel_total} RUB.")
        else:
            rooms = option.hotel.get("rooms_count", 1)
            rows.append(f"Hotel · {option.hotel['price_per_night_rub']} RUB per room per night × {req['nights']} nights × {rooms} rooms.")
    rows.append('Catalog estimate. Confirm availability and final prices for the dates with the supplier. Return-flight pricing is not separately confirmed.' if req.get('round_trip') else 'Catalog estimate. Confirm availability and final prices for the dates with the supplier.')
    return "\n\n".join(rows)


@cl.on_chat_start
async def start():
    initialize()
    extractor = _make_extractor()
    if extractor is None:
        await cl.Message(content="⚠️ Не задан GIGACHAT_CREDENTIALS в .env — бот не сможет понимать запросы.").send()
        return
    cl.user_session.set("extractor", extractor)
    cl.user_session.set("req", {})
    from langchain_gigachat import GigaChat
    cl.user_session.set("plain", GigaChat(
        credentials=os.environ.get("GIGACHAT_CREDENTIALS", "").strip(),
        model=os.environ.get("GIGACHAT_MODEL") or "GigaChat-2",
        ca_bundle_file=os.environ.get("GIGACHAT_CA_BUNDLE_FILE") or None,
        temperature=0.2,
        timeout=30,
    ))
    await _send((
        "Привет! 👋 Я помогу подобрать поездку: перелёт и отель, а если едете на машине — только отель.\n\n"
        "Расскажите своими словами, что хотите 😊 Чего не укажете — переспрошу.\n\n"
        "Например: «Хочу в Сочи из Москвы, вдвоём на недельку, бюджет тысяч 120, с бассейном»."
    ))


@cl.on_message
@chat_turn
async def on_message(message: cl.Message):
    req = cl.user_session.get("req")
    if req is None:
        record_error("chat.start", "MissingCredentials")
        await _send("Бот не запущен — проверьте GIGACHAT_CREDENTIALS в .env.")
        return

    cl.user_session.set('turn_notice', None)
    cl.user_session.set('turn_rule_question',None)
    cl.user_session.set('turn_req_before', deepcopy(req))
    action_stamp = (message.metadata or {}).get('action_stamp')
    if action_stamp and (action_stamp != _action_stamp() or message.metadata.get('action_reply') not in (cl.user_session.get('action_replies') or [])):
        await _reply('Заявка обновилась. Используйте кнопки под последним ответом.')
        return

    prev_question = cl.user_session.get("last_question")
    prev_field = cl.user_session.get("last_field")
    prev_budget = req.get("budget_rub")
    prev_travelers = req.get("travelers_count")
    prev_origin = req.get("origin_city") or req.get("origin_named")
    text = (message.metadata or {}).get('action_reply') or message.content
    language = reply_language(text, cl.user_session.get("reply_language"))
    cl.user_session.set("reply_language", language)
    old_crisis = cl.user_session.get("crisis")
    crisis = crisis_state(text, old_crisis)
    cl.user_session.set("crisis", crisis)
    if crisis:
        if not old_crisis:
            cl.user_session.set("paused_dialog", {"pending": cl.user_session.get("pending"),
                                                "last_question": prev_question, "last_field": prev_field})
        elif crisis_state(text) is None and re.search(
            r"\b(?:поедем|едем|летим|поехать|ехать|полететь|поеду|travel|go|visit)\s+(?:в|на|to)\b", text, re.I,
        ):
            cl.user_session.set("paused_trip_text", text)
        cl.user_session.set("pending", None)
        cl.user_session.set("last_question", None)
        cl.user_session.set("last_field", None)
        await _send(crisis_reply(crisis, language, follow_up=bool(old_crisis)))
        return
    if old_crisis:
        paused = cl.user_session.get("paused_dialog") or {}
        for key in ("pending", "last_question", "last_field"):
            cl.user_session.set(key, paused.get(key))
        prev_question, prev_field = paused.get("last_question"), paused.get("last_field")
        deferred = cl.user_session.get("paused_trip_text")
        cl.user_session.set("paused_dialog", None)
        cl.user_session.set("paused_trip_text", None)
        if resume_only(text):
            if deferred:
                text = deferred
                await _reply("Хорошо, продолжим подбор.")
            else:
                next_question = _next_question(req)
                question, fields = (prev_question, prev_field) if prev_question else next_question or (
                    "Заявка сохранена. Что хотите уточнить или изменить?", ())
                cl.user_session.set("last_question", question)
                cl.user_session.set("last_field", fields)
                await _reply("Хорошо, продолжим подбор. " + question)
                return
    _chat_log("message", text=message.content, prev_question=prev_question)
    last_options = cl.user_session.get("last_options") or []
    query = text.casefold()
    budget_decision = None
    pending_budget = cl.user_session.get('pending')
    if pending_budget and pending_budget[0] in {'raise','confirm_budget'}:
        budget_decision, followup = budget_reply(text)
        if query in {'/budget yes','/budget no'}:
            budget_decision,followup = query.endswith('yes'),''
        if budget_decision is not None and cl.user_session.get('rule_offer') and not query.startswith('/budget ') and not re.search(r'бюджет|подня|подним|повыс|увелич|установ',query):
            await _reply('Сейчас есть два предложения: бюджет и фильтр. Выберите нужное кнопкой, чтобы я не изменил другое условие.')
            return
        if budget_decision is not None:
            if budget_decision:
                if pending_budget[0] == 'raise':
                    req['budget_rub'] = pending_budget[1]
                    req.pop('budget_per_person_rub',None)
                else:
                    req['budget_confirmed'] = True
            cl.user_session.set('pending',None)
            cl.user_session.set('last_question',None)
            cl.user_session.set('last_field',None)
            cl.user_session.set('rule_offer',None)
            cl.user_session.set('cancel_filter',None)
            prev_question,prev_field = None,None
            cl.user_session.set('turn_notice',f"Бюджет {'установил' if budget_decision else 'оставил'} {req.get('budget_rub')} ₽.")
            text = followup
            query = text.casefold()
            if not budget_decision and not text:
                affordable = [o for o in last_options if o.total <= req.get('budget_rub',0)]
                cl.user_session.set('last_options',affordable)
                body = (_format_options(affordable,[],req) if affordable else
                        'В этом лимите подходящего варианта нет. Можем сократить срок, изменить направление или требования. Что хотите изменить?')
                await _reply(body)
                return
    mixed = re.split(r'(?<=[.!])\s+',text)
    if len(mixed)>1 and mixed[-1].endswith('?') and re.search(r'\b(?:увелич|уменьш|сниз|подним|повыс|сократ|поменя|измени|добав|убери)\w*',mixed[0],re.I):
        cl.user_session.set('turn_rule_question',mixed[-1])
        text = ' '.join(mixed[:-1])
        query = text.casefold()
    hotel_explanation = cl.user_session.get("hotel_change_explanation")
    if hotel_explanation and (
        re.fullmatch(r"\s*(?:(?:а\s+)?почему|в ч[её]м причина|что мешает|(?:and\s+)?why)[?.!\s]*", query)
        or (re.search(r"\b(?:почему|что мешает|в ч[её]м причина|из-за чего)\b", query)
            and re.search(r"\b(?:поменя\w*|меня\w*|измен\w*|замен\w*|смен\w*|не получ\w*|не мож\w*|нельзя|"
                          r"друг\w* отел\w*|только один)\b", query))
        or re.search(r"\bwhy\b.*\b(?:can't|cannot|couldn't|won't)\b.*\b(?:change|replace|switch)\b.*\bhotel\b", query)
    ):
        await _reply(hotel_explanation)
        return
    cl.user_session.set("hotel_change_explanation", None)
    age = re.search(r"\bмне (?:вс[её] ещ[её] )?(\d{1,2})\b", query)
    if TRIP_RESET.search(query):
        cl.user_session.set("solo_minor", None)
    if age and int(age[1]) < 18 and re.search(r"без родителей|один|самостоятельн\w*", query):
        cl.user_session.set("solo_minor", int(age[1]))
    if minor := cl.user_session.get("solo_minor"):
        await _reply(f"Записан возраст {minor} лет. Для самостоятельного перелёта нужна ручная проверка: "
                     "попросите родителя или опекуна уточнить у авиакомпании правила сопровождения и документы. "
                     "До проверки я не могу подтвердить, что взрослый не нужен.")
        return
    card_action = await _card_turn(text, req, last_options) if text else None
    if card_action == "handled":
        return
    accepted_cancellation = isinstance(card_action, dict)
    tour_question = bool(req.get('destination') and re.search(r'\b(?:тур|туры|пакет)\b',query)
                         and re.search(r'предлага|покажи|како|есть|сравни',query)
                         and not re.search(r'правил|услов|отмен|порог|процент|возврат',query))
    pending = cl.user_session.get("pending")
    decision,_ = budget_reply(text)
    if not pending and req.get('budget_rub') and (not prev_field or 'budget_rub' in prev_field):
        if decision is False:
            cl.user_session.set('last_question',None)
            cl.user_session.set('last_field',None)
            await _reply(f"Бюджет оставил {req['budget_rub']} ₽. Параметры заявки не менял.")
            return
        if decision is True and query.strip(' .!?') not in {'да','давай','yes'}:
            question = f"На какую сумму установить бюджет? Сейчас {req['budget_rub']} ₽."
            cl.user_session.set('last_question',question)
            cl.user_session.set('last_field',('budget_rub','budget_currency'))
            await _reply(question)
            return
    if cl.user_session.get('rule_topic') and re.match(r'\s*(?:(?:а|и)\s+)?(?:если\b|без него|what if|and if)',query) and not re.search(r'бюджет|лимит|измен|помен|увелич|уменьш|подним|повыс|сократ',query):
        await _reply(await _answer_side(text,req))
        return
    if not accepted_cancellation and not prev_question and not pending and last_options and re.fullmatch(r"\s*(?:да|yes)[.!?\s]*", query):
        await _reply("Уточните, что именно подтвердить или изменить. Сейчас показаны варианты в пределах бюджета.")
        return
    route_choices = pending[1] if pending and pending[0] == "switch_origin" else ()
    route_reply = bind_short_reply(text, ("origin_city",)) if route_choices and re.search(r"[А-Яа-яA-Za-z]", text) else None
    short_edit = re.fullmatch(r"\s*(?:да\s*[,]?\s*)?(?:измени|поменяй|смени|замени|change it|switch it)"
                              r"(?:\s+(?:это|пожалуйста))?[.!?\s]*", query)
    route_agreement = short_edit or re.fullmatch(
        r"\s*(?:да|давай|согласен|согласна|подтверждаю|yes|go ahead)[.!\s]*", query,
    )
    confirmed_origin = None
    accept_budget_edit = bool(short_edit and pending and pending[0] == "raise")
    if route_choices and route_agreement:
        if len(route_choices) > 1:
            await _reply(prev_question)
            return
        confirmed_origin = route_choices[0]
    elif route_reply and route_reply.origin_city in route_choices:
        confirmed_origin = route_reply.origin_city
    elif route_choices and re.fullmatch(r"\s*(?:нет|не меняй|оставь как есть|no)[.!\s]*", query):
        cl.user_session.set("pending", None)
        cl.user_session.set("last_question", None)
        cl.user_session.set("last_field", None)
        await _reply("Город вылета оставил прежним. Для этого маршрута рейсов в каталоге нет. "
                     "Могу подобрать отель, если добираетесь сами.")
        return
    elif route_choices and (
        re.fullmatch(r"\s*(?:(?:а\s+)?почему|why)[?.!\s]*", query)
        or re.search(r"\bпочему\b.*(?:рейс|вылет|не сказал)", query)
    ):
        await _reply(prev_question)
        return
    elif short_edit and not accept_budget_edit:
        if pending and pending[0] == "confirm_budget":
            await _reply("На какую сумму поменять бюджет?")
            return
        await _reply("Что именно изменить? Могу поменять город вылета, даты, бюджет или отель.")
        return
    if clarification := question_clarification(text, prev_field, prev_question):
        await _reply(clarification)
        return
    if prev_field and {"with_child", "baggage_required"} <= set(prev_field) and re.fullmatch(
        r"\s*(?:да|нет|yes|no)[.!?\s]*", query,
    ):
        await _reply("Уточните, к чему относится ответ. Едет ли ребёнок и нужен ли багаж?")
        return
    if req.get("destination") and re.search(r"если.*вылет на москву.*город вылета", query):
        search = search_free_request(destination=req["destination"], origin_city="Moscow", nights=1,
                                     travelers_count=1, budget_rub=1)
        available = search["available_origins"]
        if available:
            alternatives = ", ".join(ORIGINS.get(item, item) for item in available)
            await _reply(f"Из Москвы нет рейса на это направление. Доступный город вылета: {alternatives}.")
            return
    scope, travel_text = local_request(text, cl.user_session.get("local_scope"))
    information = boundary_answer(text, req, last_options, language)
    if not information and scope in {None, "maps"}:
        information = landmark_answer(text, language)
    if information:
        await _reply(information)
        return
    if scope:
        cl.user_session.set("local_scope", scope)
        await _reply(local_scope_reply(scope, language, text))
        if not travel_text:
            return
        text = travel_text
        query = text.casefold()
    if clarification := clarify_local_request(text, language, active_trip=bool(req or prev_question), has_options=bool(last_options)):
        await _reply(clarification)
        return
    if re.search(r"\b(?:ночн\w* прил[её]т|night arrival)\b", query) or (
        cl.user_session.get("last_info") == "night" and re.search(r"23:00|06:00", query)
    ):
        cl.user_session.set("last_info", "night")
        limit = ("Night arrival starts at 23:00 and ends at 06:00 local time. At exactly 23:00 it counts as night. "
                 "Source: Travel Rules, Timing and Configuration." if language == "en" else
                 "Ночным считается прилёт с 23:00 включительно до 06:00 по местному времени. "
                 "Источник: «Регламент поведения агента», раздел «Пороги и конфигурация».")
        await _reply(limit)
        return
    if language == "en" and last_options and re.search(r"\b(?:cheapest (?:option|hotel)|exact total)\b", query) and "breakfast" not in query:
        option = min(last_options, key=lambda o: o.total)
        await _reply(f"Cheapest displayed option: {_hotel_label(option.hotel)}, {option.total} RUB total for the trip.")
        return
    policy = _package_policy(text)
    if policy:
        await _reply(policy)
        return
    if re.search(r'\b(?:почему|зачем)\b.*\b(?:тур|пакет)\b',query) and last_options:
        package = next((o for o in last_options if o.tour_id),None)
        await _reply((f"В подборке есть пакет за {package.total} ₽. " + _package_comparison(package)) if package else
                     'В текущей подборке пакета нет. ' + (cl.user_session.get('last_change') or 'На текущие даты и состав его цена не подтверждена; показан раздельный вариант.'))
        return
    if re.search(r"\bкак (?:оформ\w*|брони\w*)\b", query) and re.search(r"\bрасскажи|не делай\b", query):
        await _reply("Сначала выберите вариант. Затем у поставщика проверьте наличие, окончательную цену, документы "
                     "и условия отмены. Оплату и бронирование оформляет поставщик.")
        return
    if "отмен" in query and "бесплатн" in query and re.search(r"возврат|возвраща", query):
        await _reply("Бесплатная отмена применяется, только если она явно указана для конкретного тарифа. "
                     "Условия отеля и перелёта проверяются отдельно. Для полного возврата нужно знать сумму, срок отмены "
                     "и условия поставщика. Источник: «Правила бронирования и изменений», раздел «Возвраты и отмены».")
        return
    last_change = cl.user_session.get("last_change")
    if last_change and re.search(r"\b(?:почему сейчас|почему.*пакет|с прошлой выдачей)\b", query):
        await _reply(last_change)
        return
    cities = mentioned_destinations(query)
    compare_cities = len(cities) > 1 and bool(re.search(r"сравни|что дешевле|какой самый дешёвый", query))
    delegation = bool(re.search(r"куда скажешь|(?:выбирай|решай) (?:вс[её] )?сам|выбери одно направление|"
                                r"назначение оставляю на твой выбор|выбирай только из того|скажи,? куда ехать", query)) and not re.search(r"пока не надо|не выбирай", query)
    card_answer = None
    if not compare_cities and not TRIP_RESET.search(query) and not hotel_change_intent(text) and not re.search(r'\b(?:правил\w*|документ\w*|регламент\w*|когда выбирать)\b',query):
        card_answer = catalog_answer(text, last_options, req)
        if card_answer is None and language == "en":
            card_answer = catalog_answer(normalized_english(text), last_options, req)
    combined_catalog_question = bool(card_answer and re.search(r"\bвместо\b.*\bпроверь\b", text, re.I))
    if card_answer and not combined_catalog_question:
        await _reply(card_answer)
        return
    if combined_catalog_question:
        text = re.split(r"\b(?:и\s+)?проверь\b", text, maxsplit=1, flags=re.I)[0].strip()
    zero_budget = bool(re.search(r"\b(?:бюджет|лимит)\b.{0,12}\b(?:0|ноль)\s*(?:₽|руб\w*)", query))
    periods = []
    for day, end_day, month, year in re.findall(rf"\b(\d{{1,2}})\s*[-–—]\s*(\d{{1,2}})\s+({'|'.join(MONTHS)})\s+(\d{{4}})", query):
        month_no = 1 + MONTHS.index(month)
        try:
            start_day, stop_day = date(int(year), month_no, int(day)), date(int(year), month_no, int(end_day))
        except ValueError:
            continue
        if stop_day > start_day >= date.today():
            periods.append((f"{day}–{end_day} {month}", (stop_day - start_day).days))
    cached = cl.user_session.get("comparison")
    compare_request = compare_cities
    compare_request |= len(periods) > 1
    if cached and re.search(r"не выбирай период|дешевле.*первого варианта", query):
        candidate, old_cities, old_periods = cached
        if cities and re.match(r"\s*теперь только\b", query):
            req = {**deepcopy(candidate), "destination": cities[0]}
            cl.user_session.set("req", req)
        await _reply(_compare(candidate, old_cities, old_periods))
        return
    draft = deepcopy(req)
    if not draft and cached:
        draft = deepcopy(cached[0])
    recall = bool(req and TRIP_RECALL.search(query))
    trip_inputs = cl.user_session.get("trip_inputs") or []
    async with _step(name="Понимаю запрос") as step:
        try:
            if accepted_cancellation:
                delta = TripRequestDelta(**card_action)
                apply_delta(draft, delta)
            elif budget_decision is not None and not text or card_action == 'search':
                delta = TripRequestDelta(confirm=bool(budget_decision))
            elif tour_question:
                delta = TripRequestDelta(tour_requested=True)
                apply_delta(draft,delta)
            elif confirmed_origin:
                delta = TripRequestDelta(origin_city=confirmed_origin)
                apply_delta(draft, delta)
            elif accept_budget_edit:
                delta = TripRequestDelta(confirm=True)
            elif recall:
                delta = TripRequestDelta()
                apply_delta(draft, delta, text=normalized_english(text))
                recover_missing_trip_fields(draft, trip_inputs)
            else:
                delta = await _extract(text, draft, prev_question, compare=compare_request or delegation, fields=prev_field)
            step.output = str(draft)
        except ReplyValidationError as exc:
            step.output = str(exc)
            await _reply(str(exc))
            return
        except Exception as exc:
            step.output = f"{type(exc).__name__}: {exc}"
            await _reply("🙏 Не разобрал фразу, попробуйте сказать иначе.")
            return
    if delta is None:
        return
    if delta.local_scope:
        cl.user_session.set("local_scope", delta.local_scope)
        await _reply(local_scope_reply(delta.local_scope, language, text))
        return
    cl.user_session.set("local_scope", scope)
    if compare_request:
        comparison_cities = cities or ([draft["destination"]] if draft.get("destination") else [])
        cl.user_session.set("comparison", (draft, comparison_cities, periods))
        await _reply(_compare(draft, comparison_cities, periods))
        return
    if delegation and not draft.get("visa_risk"):
        if not all(draft.get(k) for k in ("start_date", "nights", "travelers_count", "budget_rub")) or (
            draft.get("flight_needed") is not False and not draft.get("origin_city")
        ):
            cl.user_session.set("req", draft)
            await _reply("Могу рекомендовать одно направление. Назовите город вылета, даты, состав и потолок бюджета, "
                         "если ещё не указали их. Решение о поездке остаётся за вами.")
            return
        need_flight = draft.get("flight_needed") is not False
        feasible = []
        for city in cities or list(DESTINATIONS):
            candidate = {**draft, "destination": city}
            search = _priced_search(candidate, need_flight)
            constraints = merge_constraints(search, _constraints(candidate))
            options = build_options(search, constraints) if need_flight else build_hotel_options(search, constraints)
            if options:
                feasible.append((options[0], candidate))
        if feasible:
            option, req = min(feasible, key=lambda pair: pair[0].total)
            cl.user_session.set("req", req)
            cl.user_session.set("last_options", [option])
            chosen = _english_plan(req, [option]) if language == "en" else f"_Заявка: {_summary(req)}_\n\n" + _format_options([option], [], req)
            await _reply(("My recommendation is the lowest priced option in the catalog for your conditions.\n\n" if language == "en" else
                          "Рекомендую один вариант с самым низким итогом по вашим условиям.\n\n") + chosen)
            return
        cl.user_session.set("req", draft)
        await _reply("Под эти условия и бюджет вариантов из каталога нет. Какое условие вы готовы пересмотреть?")
        return
    if delta.side_question and delta.model_fields_set == {"side_question"}:
        await _reply(await _answer_side(delta.side_question, req))
        return
    if re.search(r"решени\w* о смене.*не прин|\bпока ничего не меня|\bпросто интересовался", query):
        await _reply(await _answer_side(text, {**req, **({"destination": cities[-1]} if cities else {})}))
        return
    if BUDGET_REFUSAL.search(query) and prev_budget is not None and not re.search(
        r"\b(?:максимум|потолок|лимит|бюджет|оставь планку|снизь|сократи|уменьши)\s+(?:(?:теперь|ровно|до)\s+)*\d", query,
    ) and not re.search(r"\bоставь\s+\d", query):
        for field in ("budget_rub", "budget_per_person_rub", "budget_currency"):
            draft.pop(field, None)
            if field in req:
                draft[field] = req[field]
    if (prev_budget and delta.budget_rub and not delta.budget_per_person and not delta.reset
            and draft.get("budget_rub") != prev_budget and not BUDGET_REFUSAL.search(query)
            and re.match(r"\s*(?:а\s+)?если\s+(?:повыс|подним|увелич|сниз)\w*\b", query)):
        new_budget = draft["budget_rub"]
        details = f"Могу проверить поездку при лимите {new_budget} ₽."
        if not draft.get("visa_risk") and _next_question(draft) is None:
            need_flight = draft.get("flight_needed") is not False
            preview = _priced_search(draft, need_flight)
            minimum = min_feasible_total(preview, merge_constraints(preview, _constraints(draft)), flight_needed=need_flight)
            if minimum is not None and minimum <= new_budget:
                details = f"При лимите {new_budget} ₽ самый доступный вариант по вашим условиям стоит {minimum} ₽."
            else:
                details = f"При лимите {new_budget} ₽ подходящих вариантов в каталоге нет."
        question = f"{details} Текущий бюджет {prev_budget} ₽. Установить {new_budget} ₽?"
        cl.user_session.set("pending", ("raise", new_budget))
        cl.user_session.set("last_question", question)
        cl.user_session.set("last_field", ("confirm", "budget_rub", "cheaper"))
        await _reply(question)
        return
    request_changed = draft != req
    if request_changed:
        cl.user_session.set("rule_topic",None)
    fresh_request = not req.get("destination") or delta.reset
    req = draft
    cl.user_session.set("req", req)
    if delta.reset:
        trip_inputs = []
    if request_changed and not recall and not confirmed_origin:
        trip_inputs = [*trip_inputs[-11:], normalized_english(text)]
    cl.user_session.set("trip_inputs", trip_inputs)
    origin = req.get("origin_city") or req.get("origin_named")
    origin_note = ""
    if delta.round_trip is False and req.get('flight_needed') is not False:
        origin_note = 'Записал перелёт в одну сторону. Покажу ориентировочный расчёт по каталогу.\n\n'
    if prev_origin and origin and prev_origin != origin and req.get("flight_needed") is not False and not delta.reset:
        source = f"из {ORIGINS_GEN[origin]}" if origin in ORIGINS_GEN else f"из города «{origin}»"
        origin_note = f"Изменил город вылета. Теперь вылет {source}.\n\n"
    if zero_budget:
        req["budget_rub"] = 0
        req.pop("budget_per_person_rub", None)
        await _reply("Бюджет 0 ₽ не покрывает платные варианты каталога. Назовите сумму больше нуля, если готовы её выделить.",
                     prefix=origin_note)
        return
    cl.user_session.set("last_question", None)
    cl.user_session.set("last_field", None)
    pending = cl.user_session.get("pending")
    cl.user_session.set("pending", None)
    if pending and pending[0] in {"raise", "confirm_budget"} and not delta.reset:
        kind, value = pending
        agreement = accept_budget_edit or re.fullmatch(
            r"\s*(?:да|давай|согласен|согласна|подтверждаю|да[ ,]+(?:подними|повышай)|подними|повышай)[.!\s]*", query,
        )
        agreed = bool(agreement and delta.budget_rub is None and not delta.budget_currency and not BUDGET_REFUSAL.search(query))
        if kind == "confirm_budget":
            agreed |= bool(re.match(r"\s*да[, ]+точно\b", query) or delta.budget_rub is not None and delta.budget_rub == prev_budget)
        if agreed:
            delta.confirm = True
            if kind == "raise":
                req["budget_rub"] = value
                req.pop("budget_per_person_rub", None)
            else:
                req["budget_confirmed"] = True

    filled = {name for name in TripRequestDelta.model_fields if getattr(delta, name) is not None}
    if delta.reset or delta.visa_risk:
        cl.user_session.set("last_options", [])
    _chat_log("delta", filled=sorted(filled), req=req)
    if not filled and re.match(
        r"\s*(привет|ку|здравств|добрый|доброе|салют|хай|спасибо|благодар|пока|до свидания)",
        message.content.casefold(),
    ):
        text = message.content.casefold()
        if "спасибо" in text or "благодар" in text:
            reply = "Рад помочь! 😊 Скажите, если что-то поменять в подборе."
        elif "пока" in text or "до свидания" in text:
            reply = "До связи! 👋 Хорошей поездки."
        else:
            reply = "Привет! 👋 Рад вас видеть. Расскажите, куда хотите поехать — подберу перелёт и отель 😊"
            next_question = _next_question(req)
            if next_question:
                reply += "\n\n" + next_question[0]
                cl.user_session.set("last_question", next_question[0])
                cl.user_session.set("last_field", next_question[1])
        await _reply(reply)
        return
    if not filled and not req and not prev_question:
        await _reply("What would you like me to find or check? I can look up flights and hotels in the travel catalog."
                     if language == "en" else
                     "Что хотите найти или проверить? Могу подобрать перелёт и отель по каталогу.")
        return

    if req.get("visa_risk"):
        budget = req.get("budget_rub")
        update = f"Записал новый бюджет {budget} ₽. " if budget and budget != prev_budget else ""
        await _reply(update + "🛂 Для этой поездки нужна ручная проверка документов. Подбор пока на паузе.",
                     prefix=origin_note)
        return

    if origin and req.get("destination") and req.get("flight_needed") is not False:
        origins = flight_origins(req["destination"])
        if origin not in origins:
            await _reply_unavailable_origin(req, origins, prefix=origin_note, hotel_change=bool(delta.hotel_change))
            return

    if req.get("start_date"):
        try:
            start = date.fromisoformat(req["start_date"])
            if req.get("end_date"):
                date.fromisoformat(req["end_date"])
        except ValueError:
            question = "📅 Такой даты в календаре нет. Назовите действительные даты заезда и выезда."
            cl.user_session.set("last_question", question)
            cl.user_session.set("last_field", ("start_date", "end_date"))
            await _reply(question, prefix=origin_note)
            return
        if start is not None and start < date.today():
            req.pop("start_date", None)
            req.pop("end_date", None)
            question = f"📅 Дата {start.isoformat()} уже прошла. Назовите будущую дату начала поездки."
            cl.user_session.set("last_question", question)
            cl.user_session.set("last_field", ("start_date", "end_date"))
            await _reply(question, prefix=origin_note)
            return

    if not recall and prev_question and prev_field and not filled & set(prev_field) and not filled - set(prev_field):
        question = "🙏 Извините, не так понял. " + prev_question.removeprefix("🙏 Извините, не так понял. ")
        cl.user_session.set("last_question", question)
        cl.user_session.set("last_field", prev_field)
        await _reply(question, prefix=origin_note)
        return

    if req.get("budget_currency"):
        question = "💱 Цены у меня в рублях, валюту я не пересчитываю. Назовите бюджет в рублях."
        cl.user_session.set("last_question", question)
        cl.user_session.set("last_field", ("budget_rub", "budget_currency"))
        await _reply(question, prefix=origin_note)
        return

    if delta.buy_requested and re.search(r"\b(?<!не )(?:забронируй|бронируй|куп\w*|оплат\w*|оформи)\b", text, re.I):
        await _reply(
            "🛒 Бронирование и оплату я не выполняю: это прототип подбора. "
            "Могу показать подборку ещё раз или поменять условия — скажите, что изменить 😊"
        )
        return

    if req.get("travelers_count", 0) > 20:
        question = ("👥 Для групп больше 20 человек подбор не считаю: данные по отелям не покрывают "
                    "такой состав. Назовите состав до 20 человек.")
        cl.user_session.set("last_question", question)
        cl.user_session.set("last_field", ("travelers_count",))
        await _reply(question)
        return

    if req.get("with_child") and req.get("travelers_count") == 1:
        question = "🧸 С ребёнком один не поедут: ребёнок считается человеком. Уточните состав."
        cl.user_session.set("last_question", question)
        cl.user_session.set("last_field", ("travelers_count", "with_child"))
        await _reply(question)
        return

    if "nights" in req and not 1 <= req["nights"] <= 60:
        question = (f"🌙 Длительность {req['nights']} {nights_word(req['nights'])} не поддерживается. "
                    "Каталог рассчитан на срок от 1 до 60 ночей. Уточните длительность.")
        cl.user_session.set("last_question", question)
        cl.user_session.set("last_field", ("nights",))
        await _reply(question)
        return

    if delta.capabilities:
        await _reply(
            "Я подборщик поездок 😊 Понимаю свободную речь, собираю заявку (город, даты, состав, бюджет, "
            "багаж, ребёнок), подбираю веер вариантов с ценой за всех и на человека, пересобираю при "
            "изменениях и честно говорю, если вариантов нет или направление не покрыто. Правила соблюдаю: "
            "ночные прилёты при ребёнке не предлагаю, бюджет и багаж проверяю. Бронирование не выполняю."
        )
        return

    if (delta.side_question and not (delta.why_price or delta.package_price)
            and not (filled - {"side_question", "confirm", "capabilities", "destination_code"})):
        await _reply(await _answer_side(delta.side_question, req))
        return

    budget = req.get("budget_rub")
    if budget and budget < 1000 and not req.get("budget_confirmed"):
        question = (f"🤔 Бюджет {budget} ₽ на всю поездку — точно? "
                    f"Может, имели в виду {budget * 1000} ₽? Ответьте суммой или «да, точно».")
        cl.user_session.set("pending", ("confirm_budget", None))
        cl.user_session.set("last_question", question)
        cl.user_session.set("last_field", ("confirm", "budget_rub"))
        await _reply(question)
        return

    compact = language == "ru" and fresh_request and all(req.get(key) for key in ("nights", "travelers_count", "budget_rub"))
    next_question = _next_question(req, compact=compact)
    if next_question:
        question, fields = next_question
        cl.user_session.set("last_question", question)
        cl.user_session.set("last_field", fields)
        out_of_order = bool(request_changed and prev_field and not filled & set(prev_field))
        summary = _summary(req)
        lead = origin_note
        if summary and (recall or compact or out_of_order):
            lead += f"Уже записал {summary}.\n\n"
        await _reply(question, prefix=lead)
        return

    need_flight = req.get("flight_needed") is not False
    hotel_change_note = ""
    async with _step(name="Подбираю варианты") as step:
        try:
            search = _priced_search(req, need_flight)
            if need_flight and not search["flights"]:
                await _reply_unavailable_origin(req, search["available_origins"], prefix=origin_note,
                                                hotel_change=bool(delta.hotel_change))
                return
            merged = merge_constraints(search, _constraints(req))
            tour_requested = bool(req.get("tour_requested"))
            options = (build_options(search, merged, tour_requested=tour_requested)
                       if need_flight else build_hotel_options(search, merged))
            matching_hotels = [hotel for hotel in search["hotels"] if not hotel_violations(hotel, merged)]
            current = last_options[0].hotel if last_options and not delta.reset else None
            if delta.hotel_change and current and current.get("destination") == req["destination"]:
                different = [hotel for hotel in matching_hotels if hotel["hotel_id"] != current["hotel_id"]]
                upgrade = delta.hotel_change == "more_expensive"
                candidates = [hotel for hotel in different if not upgrade or
                              hotel["price_per_night_rub"] > current["price_per_night_rub"]]
                alternative = _with_hotels(search, candidates)
                replacements = (build_options(alternative, merged, tour_requested=tour_requested)
                                if need_flight else build_hotel_options(alternative, merged))
                if replacements:
                    for option in replacements:
                        if not option.tour_id:
                            option.label = "Отель дороже" if upgrade else "Другой отель"
                    search, options = alternative, replacements
                else:
                    minimum = min_feasible_total(alternative, merged, flight_needed=need_flight)
                    if minimum is not None and minimum > req["budget_rub"]:
                        reason = (f"Поездка с другим подходящим отелем стоит от {minimum} ₽, "
                                  f"а текущий бюджет — {req['budget_rub']} ₽.")
                    elif upgrade and different and not candidates:
                        top = max(different, key=lambda hotel: hotel["price_per_night_rub"])
                        reason = (f"У остальных подходящих отелей цена за ночь не выше текущих "
                                  f"{current['price_per_night_rub']} ₽. Самый дорогой из них — "
                                  f"«{_hotel_label(top)}» за {top['price_per_night_rub']} ₽ за ночь.")
                    elif candidates and need_flight:
                        reason = flight_filter_reason(alternative, merged)
                    else:
                        reason = hotel_filter_reason(search, merged, current=current)
                    hotel_change_note = "😔 Поменять отель не получится. " + reason
                    cl.user_session.set("hotel_change_explanation", hotel_change_note)
                    still_available = [option for option in options if option.hotel["hotel_id"] == current["hotel_id"]]
                    if still_available:
                        cl.user_session.set("last_options", still_available)
                        update = f"Записал новый бюджет {req['budget_rub']} ₽. " if req["budget_rub"] != prev_budget else ""
                        hotel_name = _hotel_label(current)
                        kept = f" Оставил «{hotel_name}»." if hotel_name not in reason else ""
                        await _reply(update + hotel_change_note + kept, prefix=origin_note)
                        return
            hints = upgrade_hints(search, merged, options) if need_flight else []
            step.output = _summary(req)
        except ValueError as exc:
            record_error("catalog.search", exc)
            await _send(f"{exc}. Уточните направление или параметры.")
            return
        except Exception as exc:
            step.output = f"{type(exc).__name__}: {exc}"
            await _reply("😔 Подбор не удался, попробуйте ещё раз или измените условия.")
            return

    note = f"{card_answer}\n\n" if combined_catalog_question else ""
    if hotel_change_note:
        note += hotel_change_note + "\n\n"
    prior_tour = next((option for option in last_options if option.tour_id), None)
    if delta.reset:
        cl.user_session.set("last_change", None)
    elif prior_tour and not any(option.tour_id == prior_tour.tour_id for option in options):
        if prior_tour.total > req["budget_rub"]:
            why = f"Пакет за {prior_tour.total} ₽ превышает новый лимит на {prior_tour.total - req['budget_rub']} ₽."
        elif not any(tour["tour_id"] == prior_tour.tour_id and tour["total_price_rub"] for tour in search["tours"]):
            why = "У прежнего пакета нет подтверждённой цены на новый срок, состав или маршрут."
        else:
            why = "Прежний пакет больше не проходит все текущие условия подбора."
        cl.user_session.set("last_change", why)
        note += why + "\n\n"
    if delta.cheaper and delta.budget_rub is None:
        cheapest = min_feasible_total(search, merged, flight_needed=need_flight)
        if cheapest is not None and cheapest < req["budget_rub"]:
            note += f"💸 Самый дешёвый вариант под ваши условия — {cheapest} ₽.\n\n"

    if need_flight and options and any(o.flight and not o.flight.get("baggage_included") for o in options):
        compromise = baggage_compromise(search["flights"])
        if compromise:
            hints.append(compromise)

    if prev_travelers is not None and req.get("travelers_count") != prev_travelers and not need_flight:
        note += "👥 Цена в каталоге указана за номер. Проверьте, достаточно ли номеров для нового состава.\n\n"

    if req.get("with_child") and req.get("baggage_required") is False:
        note += "🧳 С ребёнком багаж обязателен по правилам: учёл его в подборе, несмотря на «не нужен».\n\n"

    if not options:
        cl.user_session.set('last_options',[])
        cheapest = min_feasible_total(search, merged, flight_needed=need_flight)
        if cheapest is not None:
            trial = {**search, "request": {**search["request"], "budget_rub": cheapest}}
            candidates = build_options(trial, merged) if need_flight else build_hotel_options(trial, merged)
            question = (note + f"💡 В бюджете {req['budget_rub']} ₽ варианта нет. "
                        f"Минимально возможная цена под ваши условия — {cheapest} ₽ "
                        f"({round(cheapest / req['travelers_count'])} ₽ на человека).")
            if req.get("rooms_count", 1) > 1 and candidates:
                hotel = candidates[0].hotel
                question += (f" За отель: {hotel['price_per_night_rub']} ₽ за номер за ночь × "
                             f"{req['nights']} ноч. × {req['rooms_count']} ном. Наличие на даты не подтверждено.")
            if BUDGET_REFUSAL.search(query):
                await _reply(question + " Оставил прежний лимит." if req["budget_rub"] == prev_budget else question,
                             prefix=origin_note)
                return
            question += f" Поднять бюджет до {cheapest} ₽?"
            cl.user_session.set("pending", ("raise", cheapest))
            cl.user_session.set("last_question", question)
            cl.user_session.set("last_field", ("confirm", "budget_rub", "cheaper"))
            await _reply(question, prefix=origin_note)
            return
        if not hotel_change_note:
            reason = (hotel_filter_reason(search, merged) if not matching_hotels
                      else flight_filter_reason(_with_hotels(search, matching_hotels), merged))
            note += f"😔 Под эти условия варианта нет. {reason}"
        await _reply(note.strip(), prefix=origin_note)
        return

    package_price = delta.package_price or (
        ("?" in query or re.search(r"\b(?:подтверди|уточни)\b", query))
        and re.search(r"\bпакет\w*[^.!?]{0,80}(?:по (?:этой|той) же цене|цена\w*|"
                      r"действу\w* на|применим\w* к)\b", query)
    )
    if (delta.why_price or package_price) and delta.budget_rub is None:
        if request_changed:
            cl.user_session.set("last_options", options)
        shown = last_options if last_options and not request_changed else options
        base = (next((o for o in options if o.tour_id), None) if package_price
                else shown[0])
        if base is None:
            detail = cl.user_session.get("last_change") or "В каталоге нет подтверждённой цены пакета на текущие условия."
            await _reply("В текущей подборке пакетного тура нет. " + detail + " Могу объяснить цену раздельного варианта.")
            return
        per_person = round(base.total / req["travelers_count"])
        people = req["travelers_count"]
        if base.tour_id:
            breakdown = (f"💰 Пакет целиком стоит {base.total} ₽ за всех, {per_person} ₽ на человека. "
                         + _package_comparison(base))
        elif base.flight:
            breakdown = (f"💰 Цена складывается так: перелёт {base.flight_total} ₽ (тариф на состав) "
                         f"+ отель {base.hotel_total} ₽ ({base.hotel['price_per_night_rub']} ₽ × "
                         f"{req['nights']} {nights_word(req['nights'])}). Итого {base.total} ₽. "
                         f"На человека {per_person} ₽ = перелёт {round(base.flight_total / people)} ₽ "
                         f"+ отель {round(base.hotel_total / people)} ₽.")
        else:
            breakdown = (f"💰 Цена складывается так: отель {base.hotel_total} ₽ "
                         f"({base.hotel['price_per_night_rub']} ₽ × {req['nights']} "
                         f"{nights_word(req['nights'])}). Итого {base.total} ₽. "
                         f"На человека {per_person} ₽ = отель {round(base.hotel_total / people)} ₽.")
        await _reply(breakdown, outcome="готово пояснение к цене")
        return

    cl.user_session.set("last_options", options)
    note += ('Расчёт по каталогу ориентировочный. Наличие и окончательную цену на даты нужно подтвердить у поставщика. '
             + ('Отдельная цена обратного перелёта в базе отсутствует. ' if need_flight and req.get('round_trip') else '') + '\n\n')
    if tour_question and not any(option.tour_id for option in options):
        note += f"На {req['nights']} ночей под текущие условия нет подтверждённого пакета в каталоге. Даты и длительность сохранил; ниже раздельный вариант.\n\n"
    if re.search(r"\b(?:именно пакет|пакет с трансфером).*\b(?:ноч|цен)", query) and not any(option.tour_id for option in options):
        note += "Для запрошенного срока и состава в каталоге нет подтверждённой цены пакета.\n\n"
    only_hotel_reason = ""
    if not delta.hotel_change and len({option.hotel["hotel_id"] for option in options}) == 1:
        selected = options[0].hotel
        others = [hotel for hotel in matching_hotels if hotel["hotel_id"] != selected["hotel_id"]]
        if not others:
            only_hotel_reason = hotel_filter_reason(search, merged, current=selected)
        else:
            alternative = _with_hotels(search, others)
            minimum = min_feasible_total(alternative, merged, flight_needed=need_flight)
            if minimum is not None and minimum > req["budget_rub"]:
                only_hotel_reason = (f"При бюджете {req['budget_rub']} ₽ подходит только «{_hotel_label(selected)}». "
                                     f"Поездка с другим подходящим отелем стоит от {minimum} ₽.")
    if only_hotel_reason:
        note += f"😔 {only_hotel_reason}\n\n"
        cl.user_session.set("hotel_change_explanation", "😔 Поменять отель не получится. " + only_hotel_reason)
    if language == "en":
        lead = await _english_reply(note.strip()) + "\n\n" if only_hotel_reason or hotel_change_note else ""
        await _reply(lead + _english_plan(req, options), prefix=origin_note)
        return
    await _reply(
        note + f"_Заявка: {_summary(req)}_\n\n" + _format_options(options, hints, req),
        outcome=(None if len(options) == 1 or only_hotel_reason else "подбор пересчитан с новым бюджетом"
                 if prev_budget is not None and req["budget_rub"] != prev_budget else "подобраны варианты"),
        prefix=origin_note,
    )


@cl.on_chat_end
async def finish_session():
    end_session(cl.user_session.get("id"))
    if _web_rules is not None:
        await _web_rules.close()


@cl.action_callback("dialog_action")
async def policy_choice(action: cl.Action):
    stamp = action.payload.get("stamp")
    reply = action.payload.get('reply')
    if not isinstance(reply,str):
        await _reply("Это предложение уже неактуально. Условия заявки не менял.")
        return
    message = cl.Message(content=action.label, type="user_message", metadata={'action_stamp':stamp,'action_reply':reply})
    await message.send()
    from chainlit.config import config
    await config.code.on_message(message)
