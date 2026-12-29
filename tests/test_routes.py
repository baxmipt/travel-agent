import sqlite3
from contextlib import closing

import pytest

from travel_agent.db.build import build
from ui.routes import Routes


@pytest.fixture(scope="module")
def routes(tmp_path_factory):
    db = tmp_path_factory.mktemp("travel") / "data.sqlite"
    build(db)
    return Routes.load(db)


def test_origins_depend_on_actual_route(routes):
    assert routes.origins("KGD") == ["Moscow"]
    assert routes.destinations("St Petersburg") == ["DXB"]
    assert routes.origins("ZZZ") == []
    assert routes.origin_name("St Petersburg") == "Санкт-Петербург"
    assert routes.destination_name("KGD") == "Калининград"


def test_custom_catalog_without_hotels_and_duplicate_flights(tmp_path):
    path = tmp_path / "custom.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE v_flights (origin_city TEXT, destination TEXT);
            CREATE TABLE hotels (destination TEXT);
            INSERT INTO v_flights VALUES ('Rome', 'LIS'), ('Rome', 'LIS'), ('Paris', 'FCO');
            INSERT INTO hotels VALUES ('LIS');
        """)
    (tmp_path / "cities.csv").write_text("alias,code\nЛиссабон,LIS\nLisbon,LIS\n", encoding="utf-8")
    catalog = Routes.load(path)
    assert catalog.origins() == ["Rome"]
    assert catalog.destinations() == ["LIS"]
    assert catalog.destinations("Paris") == []
    assert catalog.destination_name("LIS") == "Лиссабон"
    for text in ("В Лиссабон из Rome", "из Rome в Lisbon", "из Rome в LIS"):
        assert catalog.parse_city(text, None) == {"destination_code": "LIS", "origin_city": "Rome"}


@pytest.mark.parametrize("text", ["Санкт", "СПб", "из Питера", "Санкт-Петербург", "Санкт Петербург"])
def test_origin_answer_can_be_unavailable_for_requested_destination(routes, text):
    assert routes.parse_city(text, "confirm_origin") == {"origin_city": "St Petersburg"}


def test_known_and_unknown_cities(routes):
    assert routes.parse_city("Хочу полететь в Вологду", None) == {"destination_code": "Вологду"}
    assert routes.parse_city("в Анталью", None) == {"destination_code": "AYT"}
    assert routes.parse_city("бАРСелона", "destination") == {"destination_code": "BCN"}
    assert routes.parse_city("на Алтай из Москвы", None) == {
        "destination_code": "RGK", "origin_city": "Moscow",
    }


@pytest.mark.parametrize("text", [
    "Какие правила в Казани?", "Сколько лететь из Москвы в Сочи?", "в Сочи на 7 дней",
    "из Москвы в Сочи с ребёнком", "В Сочи и когда ранний вылет?", "В Калининград?",
    "В Стамбул без проверки визы", "не в Сочи", "на неделю", "Сочи вместо Казани",
])
def test_other_intents_do_not_consume_city_answers(routes, text):
    assert routes.parse_city(text, "destination") is None
