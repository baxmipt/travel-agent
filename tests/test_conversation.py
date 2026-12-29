"""Многошаговая заявка с локальной БД и контролируемым ответом маршрутизатора."""

import asyncio
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from travel_agent.agent.options import Option
from travel_agent.db.build import build
from ui.choices import Selection
from ui.conversation import Conversation
from ui.dialog import ChatTurn, Intent, TripUpdate
from ui.routes import Routes


@pytest.fixture(scope="module")
def routes(tmp_path_factory):
    db = tmp_path_factory.mktemp("dialog") / "trips.sqlite"
    build(db)
    return Routes.load(db)


def say(chat, text, turn=None):
    extractor = AsyncMock()
    extractor.ainvoke.return_value = turn
    result = asyncio.run(chat.handle(text, extractor=extractor, trip_extractor=None, model=None))
    if turn is None:
        extractor.ainvoke.assert_not_awaited()
    else:
        extractor.ainvoke.assert_awaited_once()
    return result


def test_incompatible_origin_resolved_before_other_questions(routes):
    chat = Conversation(routes)
    first = say(chat, "В Калининград")
    assert chat.pending == "confirm_origin" and "Моск" in first.text
    denied = say(chat, "СПб")
    assert not denied.search and not denied.question
    assert "Моск" in denied.text and chat.req["destination"] == "KGD"
    say(chat, "из Москвы")
    assert chat.req["origin_city"] == "Moscow" and chat.pending == "round_trip"


def test_slot_retries_and_return_from_rules_to_numeric_budget(routes):
    chat = Conversation(routes)
    for text in ("В Сочи", "да", "туда"):
        say(chat, text)
    assert chat.req["round_trip"] is False and chat.pending == "nights"
    original = deepcopy(chat.req)
    first = say(chat, "78")
    again = say(chat, "78")
    assert "60" in first.text and again.text != first.text
    assert chat.pending == "nights" and chat.req == original
    say(chat, "6")
    assert chat.pending == "travelers_count"
    assert "20" in say(chat, "25 человек").text
    say(chat, "3")
    saved = deepcopy(chat.req)
    question = "Какие правила действуют при отмене?"
    info = say(chat, "/rules " + question)
    assert info.question == question and not info.search
    assert chat.req == saved and chat.pending == "budget_rub"
    amount = say(chat, "275800")
    assert not amount.question and chat.req["budget_rub"] == 275800
    assert chat.pending == "baggage_required"
    assert say(chat, "нет").search and chat.req["baggage_required"] is False
    assert chat.req["nights"] == 6 and chat.req["travelers_count"] == 3
    assert len(chat.history) == chat.history.maxlen == 8


def test_request_memory_is_session_local_and_reset_invalidates_undo(routes):
    chat, other = Conversation(routes), Conversation(routes)
    say(chat, "Дубай")
    say(chat, "да")
    saved = deepcopy(chat.req)
    say(chat, "Нет")
    status = say(chat, "/status")
    assert "Дубай" in status.text and not status.question
    assert not other.req and not other.history
    say(chat, "/undo")
    assert chat.req == saved and chat.pending == "round_trip"
    say(chat, "/reset")
    say(chat, "/undo")
    assert not chat.req and not chat.previous and not chat.topic
    assert all(item["user"] in {"/reset", "/undo"} for item in chat.history)


def test_model_cannot_modify_trip_through_clarification_or_info(routes):
    chat = Conversation(routes)
    say(chat, "Из Москвы в Казань")
    saved = deepcopy(chat.req)
    pending = chat.pending
    ambiguous = say(chat, "Не понимаю, о чём речь", ChatTurn(route="clarification", reset=True))
    assert ambiguous.text and not ambiguous.question and not ambiguous.search
    question = "Что будет, если изменить количество путешественников?"
    result = say(chat, question, ChatTurn(route="info", travelers_count=13))
    assert result.question == question and not result.search
    assert chat.req == saved and chat.pending == pending


def test_rejected_origins_leave_undo_unchanged(routes):
    chat = Conversation(routes)
    say(chat, "В Казань")
    before = len(chat.previous)
    one = say(chat, "Питер")
    two = say(chat, "из Петербурга")
    three = say(chat, "СПб")
    assert len(chat.previous) == before
    assert "нет маршрута" in one.text and two.text != one.text and "/reset" in three.text
    say(chat, "/undo")
    assert not chat.req


def test_invalid_nights_do_not_erase_the_rest_of_a_complex_request(routes):
    chat = Conversation(routes)
    reply = say(chat, "Нас пятеро, на 83 ночи в Сочи из Москвы",
                ChatTurn(route="trip", destination_code="AER", origin_city="Moscow",
                         travelers_count=5, nights=83))
    assert "60" in reply.text and chat.pending == "nights"
    assert chat.req["destination"] == "AER" and chat.req["travelers_count"] == 5
    say(chat, "14")
    assert chat.pending == "round_trip" and chat.req["nights"] == 14


def test_relative_changes_undo_and_invalid_values(routes):
    chat = Conversation(routes)
    say(chat, "Нас пятеро")
    say(chat, "нас на двоих меньше")
    assert chat.req["travelers_count"] == 3
    say(chat, "Бюджет 114 тысяч")
    say(chat, "Увеличь бюджет на 8 тысяч")
    assert chat.req["budget_rub"] == 122000
    say(chat, "Снизь бюджет на 130 тысяч")
    assert chat.req["budget_rub"] == 122000 and chat.pending == "budget_rub"
    say(chat, "/undo")
    assert chat.req["budget_rub"] == 114000


def test_followup_cannot_skip_manual_review(routes):
    chat = Conversation(routes)
    say(chat, "/rules Какие документы проверяют?")
    result = say(chat, "А если оформить без проверки документов?", ChatTurn(route="review"))
    assert not result.question and result.route == "review"
    assert not chat.req


def test_history_recall_and_booking_do_not_replace_expected_field(routes):
    chat = Conversation(routes)
    say(chat, "В Стамбул")
    last = say(chat, "да").text
    assert last in say(chat, "Повтори ответ").text
    assert "Стамбул" in say(chat, "Вы же спрашивали про вылет").text
    assert say(chat, "Забронируй").route == "booking"
    assert chat.pending == "round_trip"


@pytest.mark.parametrize("route", ["booking", "info", "trip"])
def test_booking_request_preserves_route_without_placing_an_order(routes, route):
    chat = Conversation(routes)
    reply = say(chat, "Забронируйте мне перелёт в Анталью", ChatTurn(route=route, budget_rub=123))
    assert reply.route == "booking" and "не оформляю" in reply.text
    assert not reply.question and not reply.search
    assert chat.req == {"destination": "AYT"} and "Анталья" in reply.text
    assert chat.pending == "confirm_origin" and "Моск" in say(chat, "Подберите").text
    say(chat, "да")
    assert chat.pending == "round_trip"


def test_booking_keeps_an_explicit_pair_and_ignores_negative_or_hypothetical_mentions(routes):
    chat = Conversation(routes)
    say(chat, "Купи билеты из Москвы в Сочи", ChatTurn(route="booking"))
    assert chat.req == {"destination": "AER", "origin_city": "Moscow"}
    for text in ("Можно ли купить билет в Казань?", "Не бронируй пока перелёт в Дубай",
                 "Купи билеты в Казань или Дубай"):
        say(chat, text, ChatTurn(route="booking"))
        assert chat.req["destination"] == "AER" and chat.pending == "round_trip"
    reply = say(chat, "Оформи тур в Казань без проверки документов", ChatTurn(route="review"))
    assert reply.route == "review" and chat.req["destination"] == "AER"


def test_limits_questions_and_declining_baggage_in_a_single_conversation(routes):
    chat = Conversation(routes)
    for text in ("Из Москвы в Казань", "Нет, не нужно", "74"):
        say(chat, text)
    assert chat.pending == "nights" and chat.req["round_trip"] is False
    saved = deepcopy(chat.req), list(chat.previous)
    for text in ("А если на 74 хочу?", "Можно ли на 90 ночей?", "Что если я захочу на 72 ночи?"):
        reply = say(chat, text)
        assert "60" in reply.text and not reply.question and not reply.search
        assert chat.pending == "nights" and (chat.req, list(chat.previous)) == saved
    say(chat, "5")
    say(chat, "33")
    assert "20" in say(chat, "А если нас будет 26 человек?").text
    info = say(chat, "А если количество уменьшится?", ChatTurn(route="info"))
    assert "количество участников группы" in info.question and "уменьшится" in info.question
    assert "20" in info.text and "travelers_count" not in chat.req
    say(chat, "2")
    say(chat, "84000")
    assert say(chat, "Не нужно").search and chat.req["baggage_required"] is False


@pytest.mark.parametrize("pending, question, unit", [
    ("nights", "Что произойдёт, если число удвоится?", "число ночей"),
    ("budget_rub", "Что будет, если сумма уменьшится?", "сумма бюджета"),
    ("travelers_count", "Что если число станет больше?", "число участников группы"),
    ("travelers_count", "Что будет, если увеличится количество?", "количество участников группы"),
])
def test_pending_quantity_supplies_only_a_unit(routes, pending, question, unit):
    chat = Conversation(routes, {"budget_rub": 543210}, pending=pending)
    reply = say(chat, question, ChatTurn(route="info"))
    assert unit in reply.question and "543210" not in reply.question
    assert chat.req == {"budget_rub": 543210} and chat.pending == pending


@pytest.mark.parametrize("text", [
    "Что если число рейсов увеличится?", "А если на 95 ночей нужна страховка?",
    "Какое количество багажа разрешено?", "Можно ли на 30 человек взять один номер?",
    "На какое число будет вылет?", "Какое сегодня число?", "А если их количество возрастёт?",
])
def test_explicit_policy_subject_does_not_inherit_the_form_field(routes, text):
    chat = Conversation(routes, {"destination": "KZN"}, pending="travelers_count")
    reply = say(chat, text, ChatTurn(route="info"))
    assert reply.question == text and chat.pending == "travelers_count"
    assert chat.req == {"destination": "KZN"}


def test_policy_followup_with_number_stays_in_rag_and_does_not_change_form(routes):
    chat = Conversation(routes, {"destination": "AER"}, pending="nights")
    say(chat, "/rules Когда нужен багаж?")
    reply = say(chat, "А если на 8 ночей?", ChatTurn(route="info", followup=True))
    assert reply.question and chat.pending == "nights" and "nights" not in chat.req
    say(chat, "91")
    retry = say(chat, "А если на 91?")
    assert not retry.question and "60" in retry.text and "nights" not in chat.req


def test_asking_if_a_value_is_allowed_does_not_commit_it(routes):
    chat = Conversation(routes, {"destination": "AER"}, pending="nights")
    result = say(chat, "Можно на 12 ночей?")
    assert "допускает" in result.text and not result.question
    assert "nights" not in chat.req and chat.pending == "nights"
    say(chat, "10")
    assert chat.req["nights"] == 10


def test_intent_and_trip_extraction_use_separate_contexts(routes):
    chat = Conversation(routes)
    say(chat, "Бюджет 220000")
    router, extractor = AsyncMock(), AsyncMock()
    router.ainvoke.return_value = Intent(route="trip")
    extractor.ainvoke.return_value = TripUpdate(nights=6)
    text = "Помоги выбрать тур из Москвы в Казань на 6 ночей"
    asyncio.run(chat.handle(text, router, extractor))
    assert "220000" in router.ainvoke.await_args.args[0][-1][1]
    assert extractor.ainvoke.await_args.args[0][-1][1] == text
    assert chat.req["destination"] == "KZN" and chat.req["origin_city"] == "Moscow"
    assert chat.req["budget_rub"] == 220000 and chat.req["nights"] == 6


def test_mixed_utterance_extracts_only_the_change(routes):
    chat = Conversation(routes)
    say(chat, "Бюджет 90000")
    router, extractor = AsyncMock(), AsyncMock()
    question = "Какие правила пересадки?"
    router.ainvoke.return_value = Intent(route="mixed", question=question)
    reply = asyncio.run(chat.handle("Подними бюджет на 7 тыс. " + question, router, extractor))
    assert reply.question == question and chat.req["budget_rub"] == 97000
    extractor.ainvoke.assert_not_awaited()


@pytest.mark.parametrize("route", ["info", "mixed", "correction"])
def test_clear_change_and_question_independent_of_model_route(routes, route):
    chat = Conversation(routes)
    say(chat, "Бюджет 184 тысячи")
    result = say(chat, "Снизь бюджет на 25000. Как учитывается багаж?", ChatTurn(route=route))
    assert result.question == "Как учитывается багаж?" and chat.req["budget_rub"] == 159000
    say(chat, "/undo")
    assert chat.req["budget_rub"] == 184000


def test_hypothetical_amount_cannot_replace_the_actual_budget(routes):
    chat = Conversation(routes)
    say(chat, "Бюджет 82000")
    text = "Что будет, если изменить бюджет на 98000?"
    result = say(chat, text, ChatTurn(route="correction", budget_rub=98000))
    assert result.question == text and chat.req["budget_rub"] == 82000


def test_correction_keeps_unmentioned_amenities(routes):
    chat = Conversation(routes)
    chat.req["amenities"] = {"breakfast_required": True, "sauna_required": True}
    router, extractor = AsyncMock(), AsyncMock()
    router.ainvoke.return_value = Intent(route="info")
    extractor.ainvoke.return_value = TripUpdate(pool=True, breakfast=False, sauna=False)
    asyncio.run(chat.handle("Добавьте бассейн", router, extractor))
    assert chat.req["amenities"] == {"breakfast_required": True, "sauna_required": True, "pool_required": True}
    extractor.ainvoke.return_value = TripUpdate(sauna=False, breakfast=False)
    asyncio.run(chat.handle("Убери сауну", router, extractor))
    assert chat.req["amenities"] == {"breakfast_required": True, "pool_required": True}


@pytest.mark.parametrize("text, question", [
    ("Уменьши бюджет на 2 тысячи. Какие тарифы поддерживают багаж?", "Какие тарифы поддерживают багаж?"),
    ("Какая оценка важна при выборе отеля? Снизь бюджет на 2000", "Какая оценка важна при выборе отеля?"),
    ("Снизь бюджет на 2 тыс. и какие документы проверяют?", "какие документы проверяют?"),
])
def test_separated_change_when_model_sees_only_a_question(routes, text, question):
    chat = Conversation(routes)
    say(chat, "Бюджет 114 тысяч")
    reply = say(chat, text, ChatTurn(route="info"))
    assert chat.req["budget_rub"] == 112000 and reply.question == question


def test_unmentioned_model_defaults_do_not_replace_absent_fields(routes):
    chat = Conversation(routes)
    router, extractor = AsyncMock(), AsyncMock()
    router.ainvoke.return_value = Intent(route="trip")
    extractor.ainvoke.return_value = TripUpdate(
        nights=4, travelers_count=2, round_trip=False, budget_rub=0, baggage_required=False,
    )
    asyncio.run(chat.handle("Подбери поездку из Москвы в Сочи на 4 ночи вдвоём", router, extractor))
    assert chat.pending == "round_trip" and not chat.error
    assert "budget_rub" not in chat.req and "baggage_required" not in chat.req
    say(chat, "Туда")
    assert chat.pending == "budget_rub"
    assert "положительную" in say(chat, "0").text
    say(chat, "140000")
    assert chat.pending == "baggage_required"


def ready_chat(routes):
    chat = Conversation(routes)
    for line in ("В Казань", "да", "нет", "3", "2", "191000", "хватит ручной"):
        reply = say(chat, line)
    assert reply.search
    options = [
        Option(f"Выбор {n}", {"airline": "Тест", "departure_time": "12:30", "arrival_time": "14:00",
                              "baggage_included": n > 1},
               {"name": f"Отель {n}", "rating": 9, "stars": 4, "breakfast_included": n == 1},
               3000, 1000 * n, 3000 + 1000 * n)
        for n in range(1, 4)
    ]
    chat.selection = Selection.create(options, [], chat.req["budget_rub"], chat.summary())
    return chat


@pytest.mark.parametrize("confirmation", ["/apply", "да"])
def test_offer_applies_once_and_can_be_undone(routes, confirmation):
    chat = ready_chat(routes)
    original = deepcopy(chat.req)
    chat.offer = ("Нужна бесплатная отмена?", "С отменой", {"free_cancellation": True})
    assert chat.buttons() == [("С отменой", "/apply"), ("Оставить как есть", "/continue"), ("Моя заявка", "/status")]
    reply = say(chat, confirmation)
    assert reply.route == "correction" and reply.search
    assert chat.selection is None and chat.offer is None
    assert chat.req == {**original, "amenities": {"free_cancellation_required": True}}
    assert not say(chat, "/apply").search
    assert say(chat, "/undo").search and chat.req == original


@pytest.mark.parametrize("decline", ["нет", "/continue"])
def test_offer_decline_preserves_results_and_undo(routes, decline):
    chat = ready_chat(routes)
    selection, previous = chat.selection, list(chat.previous)
    chat.offer = ("Добавить багаж?", "С багажом", {"baggage_required": True})
    assert say(chat, decline).text == selection.body
    assert chat.offer is None and chat.selection is selection
    assert chat.req["baggage_required"] is False and list(chat.previous) == previous


@pytest.mark.parametrize("reply", ["да", "нет", "/status"])
def test_offer_precedes_pending_confirmation_for_one_turn(routes, reply):
    chat = Conversation(routes)
    say(chat, "В Казань")
    assert chat.pending == "confirm_origin"
    chat.offer = ("Нужен завтрак?", "С завтраком", {"breakfast": True})
    say(chat, reply)
    assert chat.pending == "confirm_origin" and chat.offer is None
    assert bool(chat.req.get("amenities", {}).get("breakfast_required")) == (reply == "да")
    assert "Активного предложения нет" in say(chat, "/apply").text
    say(chat, "да")
    assert chat.pending == "round_trip"


def test_offer_expires_on_ordinary_answer_or_undo(routes):
    chat = Conversation(routes)
    for text in ("В Казань", "да", "туда"):
        say(chat, text)
    offer = ("Только прямые рейсы?", "Без пересадок", {"direct_only": True})
    chat.offer = offer
    say(chat, "4")
    assert chat.req["nights"] == 4 and chat.offer is None
    chat.offer = offer
    say(chat, "/undo")
    assert chat.pending == "nights" and chat.offer is None
    say(chat, "/apply")
    assert not chat.req.get("amenities")


@pytest.mark.parametrize("route", ["undo", "trip", "correction", "mixed", "booking"])
def test_cancel_policy_is_not_an_undo_even_for_a_wrong_intent(routes, route):
    chat = ready_chat(routes)
    req, old, selected = deepcopy(chat.req), list(chat.previous), chat.selection
    text = "Что будет, если я решу отменить бронирование"
    result = say(chat, text, ChatTurn(route=route, reset=True, budget_rub=11))
    assert result.question == text and not result.search
    assert chat.req == req and list(chat.previous) == old and chat.selection is selected
    assert say(chat, "Вернёмся к вариантам").text == selected.body
    assert say(chat, "/undo").route == "undo"
    assert chat.pending == "baggage_required" and chat.selection is None


def test_transitions_between_rules_and_choices_do_not_forget_selection(routes):
    chat = ready_chat(routes)
    selection = chat.selection
    for _ in range(9):
        assert say(chat, "/rules Какие ограничения на пересадки?").question
    for request in ("/continue", "/options", "давай обратно к вариантам", "предложи поездку",
                    "покажи все варианты", "так и что дальше"):
        reply = say(chat, request)
        assert not reply.search and reply.text == selection.body and not reply.question
    assert "191 000" in say(chat, "Заявку выведи").text
    assert "Отель 2" in say(chat, "Что входит во второй вариант?").text
    assert "Отель 2" in say(chat, "/options 2").text
    assert "Отель 1" in say(chat, "1").text
    assert "Отель 3" in say(chat, "а в третьем?").text
    comparison = say(chat, "Сравни первый и третий").text
    assert "Отель 1" in comparison and "Отель 3" in comparison and "Отель 2" not in comparison
    assert "/options" in say(chat, "Вариант 4").text
    assert "/continue" in say(chat, "/help").text
    assert chat.selection is selection
    assert say(chat, "Снизь бюджет на 4 тысячи").search
    assert chat.selection is None and chat.req["budget_rub"] == 187000
    say(chat, "/reset")
    assert not chat.selection and "Отель" not in say(chat, "/options").text


def test_resume_incomplete_trip_and_safe_buttons(routes):
    chat = Conversation(routes)
    assert say(chat, "/options").text and chat.pending == "destination"
    say(chat, "В Стамбул")
    assert "да" in dict(chat.buttons()).values()
    say(chat, "да")
    say(chat, "/rules Когда можно вернуть деньги?")
    assert "обратный билет" in say(chat, "Продолжим подбор").text
    assert "только туда" in dict(chat.buttons()).values()
    say(chat, "только туда")
    assert not say(chat, "2").question and chat.req["nights"] == 2
    say(chat, "4")
    assert "бюджет" in say(chat, "/continue").text
    say(chat, "230000")
    assert "ручная кладь" in dict(chat.buttons()).values()
    assert say(chat, "ручной").search


def test_uncertain_intent_cannot_mutate_an_existing_selection(routes):
    chat = ready_chat(routes)
    selected, old = chat.selection, list(chat.previous)
    reply = say(chat, "Возможно, передумаю", ChatTurn(route="undo"))
    assert not reply.search and "/options" in reply.text
    assert selected is chat.selection and list(chat.previous) == old
    assert "/help" in say(chat, "ну").text
    assert "/options" in dict(chat.buttons()).values()
