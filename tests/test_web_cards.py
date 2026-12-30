import asyncio
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

from travel_agent.agent.web_cards import card_details, fingerprint, referenced_cards
from travel_agent.agent import web_rag
from travel_agent.agent.schemas import AgentAnswer
from travel_agent.agent.trip_request import TripRequestDelta, apply_delta


def test_displayed_card_references_and_cancellation_do_not_change_selection():
    for city in ("Калининград", "Калининграде"):
        request = {}
        apply_delta(request, TripRequestDelta(), text=f"Только отель в {city}")
        assert request['destination'] == 'KGD'
    request = {'nights':4}
    apply_delta(request, TripRequestDelta(start_date='2027-01-18', end_date='2027-01-18'), text='С 2027-01-18')
    assert request['nights'] == 4 and request['end_date'] == '2027-01-22'
    request = {}
    apply_delta(request, TripRequestDelta(), text='on 2027-01-18 for 7 nights')
    assert request['nights'] == 7 and request['end_date'] == '2027-01-25'
    for text in ['Из Москвы в Казань на 4 ночи вдвоём, только туда, с ручной кладью. Бюджет 35 тысяч рублей.',
                 'Только ручной клади достаточно', 'Хватит ручной клади']:
        request = {}
        apply_delta(request, TripRequestDelta(baggage_required=True), text=text)
        assert request['baggage_required'] is False
    request = {}
    apply_delta(request, TripRequestDelta(), text='С багажом и с ручной кладью')
    assert request['baggage_required'] is True
    option = SimpleNamespace(label="Экономный", total=33000, flight_total=12200, hotel_total=20800,
        tour_id=None, flight={"flight_id":"F", "airline":"Pobeda", "departure_time":"21:30",
                             "arrival_time":"23:10", "baggage_included":False},
        hotel={"hotel_id":"H", "name":"Kazan Kremlin View", "stars":4, "rating":8.5,
               "breakfast_included":True, "free_cancellation":True})
    req = {"budget_rub":35000}
    before = fingerprint(req, [option])
    for text in ["Покажи первый вариант подробнее", "Details of the first option", "Что входит в вариант 1?"]:
        assert referenced_cards(text, shown=True) == [1]
    assert referenced_cards("Первый день, на 3 ночи", shown=True) == []
    assert referenced_cards("Increase budget for the second option to 150000 RUB", shown=True) == []
    result = card_details([option], [1], lambda _: "пакет")
    assert all(value in result for value in ["33000", "12200", "20800", "8.5", "бесплатная отмена", "проверять отдельно"])
    assert "В текущей подборке 1" in card_details([option], [2], lambda _: "пакет")
    package = deepcopy(option)
    package.tour_id = "T"
    result = card_details([package], [1], lambda _: "Общая цена пакета")
    assert "Общая цена пакета" in result and "12200" not in result and "20800" not in result
    assert fingerprint(req, [option]) == before


def test_recovery_requires_cited_source_and_independent_positive_verdict(monkeypatch):
    async def run():
        rules = web_rag.WebRules()
        entry = next(e for e in rules.search.entries if e['section'] == 'Возвраты и отмены')
        monkeypatch.setattr(rules, '_client', AsyncMock(return_value=object()))
        monkeypatch.setattr(rules.clauses, 'rank', lambda q: [entry])
        monkeypatch.setattr(web_rag, 'answer_with_support', AsyncMock(return_value=(AgentAnswer('info'), 'no_answer')))
        def response(text):
            return SimpleNamespace(content=text, usage_metadata={'input_tokens':30,'output_tokens':2})
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=[response('[A]'),response('RULE')]))
        answer,status,spent = await rules.answer('Можно ли бесплатно отменить бронирование?', model)
        assert status == 'verified' and answer.rule_refs and 'Бесплатная отмена' in answer.decision_rationale
        assert spent == 64
        denied = SimpleNamespace(ainvoke=AsyncMock(side_effect=[response('[A]'),response('GAP')]))
        _,status,_ = await rules.answer('Можно ли бесплатно отменить бронирование?', denied)
        assert status == 'no_answer' and denied.ainvoke.await_count == 2
    asyncio.run(run())
