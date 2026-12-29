import sqlite3
from contextlib import closing
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from travel_agent.db.build import DB_PATH
from travel_agent.agent.observability import ObservedConnection, observed

CHANGE_FIELDS = (
    "origin_city",
    "destination",
    "start_date",
    "end_date",
    "budget_rub",
    "traveler_ids",
)


def _connect(db_path: Path) -> sqlite3.Connection:
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"Database not found: {path}")
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, factory=ObservedConnection)
    conn.row_factory = sqlite3.Row
    return conn


def _group(conn: sqlite3.Connection, group_id: str) -> dict:
    row = conn.execute(
        "SELECT * FROM travel_groups WHERE group_id = ?", (group_id,)
    ).fetchone()
    if row is None:
        raise ValueError(f"Unknown group_id: {group_id}")
    return dict(row)


def _travelers(conn: sqlite3.Connection, traveler_ids: list[str]) -> list[dict]:
    travelers = []
    for traveler_id in traveler_ids:
        row = conn.execute(
            "SELECT * FROM travelers WHERE traveler_id = ?", (traveler_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown traveler_id: {traveler_id}")
        traveler = dict(row)
        traveler["preferences"] = [
            dict(preference)
            for preference in conn.execute(
                "SELECT preference_type, preference_value, comment "
                "FROM traveler_preferences WHERE traveler_id = ? ORDER BY preference_type",
                (traveler_id,),
            )
        ]
        travelers.append(traveler)
    return travelers


def _members(conn: sqlite3.Connection, group_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT traveler_id, role_in_group FROM group_members "
        "WHERE group_id = ? ORDER BY traveler_id",
        (group_id,),
    ).fetchall()
    travelers = _travelers(conn, [row["traveler_id"] for row in rows])
    for traveler, row in zip(travelers, rows):
        traveler["role_in_group"] = row["role_in_group"]
    return travelers


@observed("catalog.get_group")
def get_group(group_id: str, db_path: Path = DB_PATH) -> dict:
    with closing(_connect(db_path)) as conn:
        group = _group(conn, group_id)
        group["members"] = _members(conn, group_id)
        return group


def _snapshot(group: dict, changes: dict | None) -> dict:
    if changes is None:
        changes = {}
    if not isinstance(changes, dict):
        raise ValueError("changes must be an object")
    unknown = set(changes) - set(CHANGE_FIELDS)
    if unknown:
        raise ValueError(f"Unknown change fields: {', '.join(sorted(unknown))}")
    snapshot = {key: group[key] for key in CHANGE_FIELDS if key != "traveler_ids"}
    snapshot["group_id"] = group["group_id"]
    snapshot["group_comment"] = group["group_comment"]
    snapshot["traveler_ids"] = [member["traveler_id"] for member in group["members"]]
    snapshot.update(changes)
    for key in ("origin_city", "destination"):
        if not isinstance(snapshot[key], str) or not snapshot[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    if type(snapshot["budget_rub"]) is not int or snapshot["budget_rub"] <= 0:
        raise ValueError("budget_rub must be a positive integer")
    try:
        start = date.fromisoformat(snapshot["start_date"])
        end = date.fromisoformat(snapshot["end_date"])
    except (TypeError, ValueError) as exc:
        raise ValueError("start_date and end_date must be ISO dates") from exc
    if end <= start:
        raise ValueError("end_date must be after start_date")
    ids = snapshot["traveler_ids"]
    if (
        not isinstance(ids, list)
        or not ids
        or any(not isinstance(item, str) or not item for item in ids)
        or len(ids) != len(set(ids))
    ):
        raise ValueError("traveler_ids must be a nonempty list of unique IDs")
    snapshot["nights"] = (end - start).days
    snapshot["group_size"] = len(ids)
    return snapshot


def _scaled_price(price: int, group_size: int, priced_for: int) -> int:
    return int(
        (Decimal(price) * group_size / priced_for).quantize(
            Decimal("1"), rounding=ROUND_HALF_UP
        )
    )


@observed("catalog.search_options")
def search_options(
    group_id: str, changes: dict | None = None, db_path: Path = DB_PATH
) -> dict:
    with closing(_connect(db_path)) as conn:
        group = _group(conn, group_id)
        group["members"] = _members(conn, group_id)
        snapshot = _snapshot(group, changes)
        travelers = _travelers(conn, snapshot["traveler_ids"])
        roles = {member["traveler_id"]: member["role_in_group"] for member in group["members"]}
        for traveler in travelers:
            traveler["role_in_group"] = roles.get(traveler["traveler_id"])
        basis = conn.execute(
            "SELECT priced_for FROM price_basis WHERE group_id = ?",
            (group_id,),
        ).fetchone()
        if basis is None:
            raise ValueError(f"Unsupported destination: {snapshot['destination']}")
        priced_for = basis["priced_for"]
        flights = []
        for row in conn.execute(
            "SELECT * FROM v_flights WHERE origin_city = ? AND destination = ? "
            "ORDER BY price_rub, flight_id",
            (snapshot["origin_city"], snapshot["destination"]),
        ):
            flight = dict(row)
            flight["flight_total_rub"] = _scaled_price(
                flight["price_rub"], snapshot["group_size"], priced_for
            )
            flights.append(flight)
        if not flights:
            raise ValueError(f"Unsupported destination: {snapshot['destination']}")
        hotels = []
        for row in conn.execute(
            "SELECT * FROM hotels WHERE destination = ? ORDER BY price_per_night_rub, hotel_id",
            (snapshot["destination"],),
        ):
            hotel = dict(row)
            hotel["nights"] = snapshot["nights"]
            hotel["hotel_total_rub"] = hotel["price_per_night_rub"] * snapshot["nights"]
            hotels.append(hotel)
        options = [
            {
                "flight_id": flight["flight_id"],
                "hotel_id": hotel["hotel_id"],
                "flight_total_rub": flight["flight_total_rub"],
                "hotel_total_rub": hotel["hotel_total_rub"],
                "total_price_rub": flight["flight_total_rub"] + hotel["hotel_total_rub"],
                "within_budget": flight["flight_total_rub"] + hotel["hotel_total_rub"]
                <= snapshot["budget_rub"],
            }
            for flight in flights
            for hotel in hotels
        ]
        options.sort(key=lambda item: (item["total_price_rub"], item["flight_id"], item["hotel_id"]))
        tours = []
        for row in conn.execute(
            "SELECT t.*, tf.flight_id, tf.basis AS flight_link_basis "
            "FROM tours AS t JOIN tour_flights AS tf ON tf.tour_id = t.tour_id "
            "JOIN flights AS f ON f.flight_id = tf.flight_id "
            "WHERE t.destination = ? AND f.origin_city = ? "
            "ORDER BY t.total_price_rub, t.tour_id",
            (snapshot["destination"], snapshot["origin_city"]),
        ):
            tour = dict(row)
            tour["listed_price_rub"] = tour.pop("total_price_rub")
            tour["price_valid_for_group_size"] = snapshot["group_size"] == priced_for
            tour["total_price_rub"] = (
                tour["listed_price_rub"] if tour["price_valid_for_group_size"] else None
            )
            tour["within_budget"] = (
                tour["total_price_rub"] <= snapshot["budget_rub"]
                if tour["price_valid_for_group_size"]
                else None
            )
            tours.append(tour)
        return {
            "request": snapshot,
            "travelers": travelers,
            "priced_for": priced_for,
            "flights": flights,
            "hotels": hotels,
            "tours": tours,
            "trip_options": options,
        }


def _flight_origins(conn: sqlite3.Connection, destination: str) -> list[str]:
    return [row["origin_city"] for row in conn.execute(
        "SELECT DISTINCT origin_city FROM flights WHERE destination = ? ORDER BY origin_city", (destination,),
    )]


@observed("catalog.flight_origins")
def flight_origins(destination: str, *, db_path: Path = DB_PATH) -> list[str]:
    with closing(_connect(db_path)) as conn:
        return _flight_origins(conn, destination.upper())


@observed("catalog.search_free_request")
def search_free_request(
    *,
    destination: str,
    origin_city: str,
    nights: int,
    travelers_count: int,
    budget_rub: int,
    flight_needed: bool = True,
    rooms_count: int = 1,
    db_path: Path = DB_PATH,
) -> dict:
    """Подбор по свободной заявке пользователя, без готовой группы в БД.

    Цена рейса в данных выставлена на состав группы-владельца направления (price_basis),
    поэтому для заявки масштабируется отношением числа путешественников к priced_for.
    Тур доступен только для состава, на который выставлена его цена.
    """
    if travelers_count < 1:
        raise ValueError("travelers_count must be a positive integer")
    if budget_rub <= 0:
        raise ValueError("budget_rub must be a positive integer")
    if nights < 1:
        raise ValueError("nights must be a positive integer")
    if rooms_count < 1:
        raise ValueError("rooms_count must be a positive integer")
    destination = destination.upper()
    snapshot = {
        "origin_city": origin_city,
        "destination": destination,
        "budget_rub": budget_rub,
        "nights": nights,
        "group_size": travelers_count,
        "rooms_count": rooms_count,
        "group_comment": "",
        "traveler_ids": [f"guest-{i + 1}" for i in range(travelers_count)],
    }
    with closing(_connect(db_path)) as conn:
        basis = conn.execute(
            "SELECT priced_for, g.start_date, g.end_date FROM price_basis p "
            "JOIN travel_groups g USING(group_id) WHERE p.destination = ? ORDER BY p.group_id LIMIT 1",
            (destination,),
        ).fetchone()
        priced_for = basis["priced_for"] if basis else 1
        reference_nights = (date.fromisoformat(basis["end_date"]) - date.fromisoformat(basis["start_date"])).days if basis else None
        flights = []
        available_origins = []
        if flight_needed:
            for row in conn.execute(
                "SELECT * FROM v_flights WHERE origin_city = ? AND destination = ? "
                "ORDER BY price_rub, flight_id",
                (origin_city, destination),
            ):
                flight = dict(row)
                flight["flight_total_rub"] = _scaled_price(flight["price_rub"], travelers_count, priced_for)
                flights.append(flight)
            if not flights:
                available_origins = _flight_origins(conn, destination)
        hotels = []
        for row in conn.execute(
            "SELECT * FROM hotels WHERE destination = ? ORDER BY price_per_night_rub, hotel_id",
            (destination,),
        ):
            hotel = dict(row)
            hotel["nights"] = nights
            hotel["rooms_count"] = rooms_count
            hotel["hotel_total_rub"] = hotel["price_per_night_rub"] * nights * rooms_count
            hotels.append(hotel)
        if not hotels:
            raise ValueError(f"Unsupported destination: {destination}")
        options = [
            {
                "flight_id": flight["flight_id"],
                "hotel_id": hotel["hotel_id"],
                "flight_total_rub": flight["flight_total_rub"],
                "hotel_total_rub": hotel["hotel_total_rub"],
                "total_price_rub": flight["flight_total_rub"] + hotel["hotel_total_rub"],
                "within_budget": flight["flight_total_rub"] + hotel["hotel_total_rub"] <= budget_rub,
            }
            for flight in flights
            for hotel in hotels
        ]
        options.sort(key=lambda item: (item["total_price_rub"], item["flight_id"], item["hotel_id"]))
        tours = []
        if flight_needed:
            for row in conn.execute(
                "SELECT t.*, tf.flight_id, tf.basis AS flight_link_basis "
                "FROM tours AS t JOIN tour_flights AS tf ON tf.tour_id = t.tour_id "
                "JOIN flights AS f ON f.flight_id = tf.flight_id "
                "WHERE t.destination = ? AND f.origin_city = ? "
                "ORDER BY t.total_price_rub, t.tour_id",
                (destination, origin_city),
            ):
                tour = dict(row)
                tour["listed_price_rub"] = tour.pop("total_price_rub")
                tour["price_valid_for_group_size"] = travelers_count == priced_for
                tour["price_valid_for_request"] = tour["price_valid_for_group_size"] and nights == reference_nights and rooms_count == 1
                tour["total_price_rub"] = (
                    tour["listed_price_rub"] if tour["price_valid_for_request"] else None
                )
                tour["within_budget"] = (
                    tour["listed_price_rub"] <= budget_rub
                    if tour["price_valid_for_request"]
                    else None
                )
                tours.append(tour)
    return {
        "request": snapshot,
        "travelers": [],
        "priced_for": priced_for,
        "flights": flights,
        "available_origins": available_origins,
        "hotels": hotels,
        "tours": tours,
        "trip_options": options,
    }
