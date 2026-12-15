PRAGMA foreign_keys = ON;

CREATE TABLE travelers (
    traveler_id     TEXT PRIMARY KEY,
    full_name       TEXT NOT NULL,
    age             INTEGER NOT NULL CHECK (age >= 0),
    citizenship     TEXT NOT NULL,
    home_airport    TEXT NOT NULL,
    loyalty_program TEXT NOT NULL,
    notes           TEXT NOT NULL
);

CREATE TABLE travel_groups (
    group_id        TEXT PRIMARY KEY,
    origin_city     TEXT NOT NULL,
    destination     TEXT NOT NULL,
    start_date      TEXT NOT NULL,
    end_date        TEXT NOT NULL,
    budget_rub      INTEGER NOT NULL CHECK (budget_rub > 0),
    group_comment   TEXT NOT NULL,
    CHECK (end_date >= start_date)
);

CREATE TABLE group_members (
    group_id        TEXT NOT NULL REFERENCES travel_groups (group_id),
    traveler_id     TEXT NOT NULL REFERENCES travelers (traveler_id),
    role_in_group   TEXT NOT NULL,
    PRIMARY KEY (group_id, traveler_id)
);

CREATE TABLE traveler_preferences (
    traveler_id         TEXT NOT NULL REFERENCES travelers (traveler_id),
    preference_type     TEXT NOT NULL,
    preference_value    TEXT NOT NULL,
    comment             TEXT NOT NULL,
    PRIMARY KEY (traveler_id, preference_type)
);

CREATE TABLE flights (
    flight_id         TEXT PRIMARY KEY,
    origin_city       TEXT NOT NULL,
    destination       TEXT NOT NULL,
    price_rub         INTEGER NOT NULL CHECK (price_rub > 0),
    baggage_included  INTEGER NOT NULL CHECK (baggage_included IN (0, 1)),
    stops             INTEGER NOT NULL CHECK (stops >= 0),
    departure_time    TEXT NOT NULL,
    arrival_time      TEXT NOT NULL,
    fare_type         TEXT NOT NULL,
    notes             TEXT NOT NULL,
    airline           TEXT NOT NULL DEFAULT ''
);

CREATE TABLE hotels (
    hotel_id             TEXT PRIMARY KEY,
    name                 TEXT NOT NULL DEFAULT '',
    destination          TEXT NOT NULL,
    stars                INTEGER NOT NULL CHECK (stars BETWEEN 1 AND 5),
    price_per_night_rub  INTEGER NOT NULL CHECK (price_per_night_rub > 0),
    breakfast_included   INTEGER NOT NULL CHECK (breakfast_included IN (0, 1)),
    free_cancellation    INTEGER NOT NULL CHECK (free_cancellation IN (0, 1)),
    rating               REAL NOT NULL CHECK (rating BETWEEN 0 AND 10),
    notes                TEXT NOT NULL,
    pool                 INTEGER NOT NULL DEFAULT 0 CHECK (pool IN (0, 1)),
    sauna                INTEGER NOT NULL DEFAULT 0 CHECK (sauna IN (0, 1)),
    air_conditioning     INTEGER NOT NULL DEFAULT 0 CHECK (air_conditioning IN (0, 1)),
    wifi                 INTEGER NOT NULL DEFAULT 1 CHECK (wifi IN (0, 1)),
    parking              INTEGER NOT NULL DEFAULT 0 CHECK (parking IN (0, 1)),
    beach                INTEGER NOT NULL DEFAULT 0 CHECK (beach IN (0, 1)),
    city_center          INTEGER NOT NULL DEFAULT 0 CHECK (city_center IN (0, 1)),
    family_room          INTEGER NOT NULL DEFAULT 0 CHECK (family_room IN (0, 1))
);

CREATE TABLE tours (
    tour_id            TEXT PRIMARY KEY,
    destination        TEXT NOT NULL,
    total_price_rub    INTEGER NOT NULL CHECK (total_price_rub > 0),
    includes_flight    INTEGER NOT NULL CHECK (includes_flight IN (0, 1)),
    includes_transfer  INTEGER NOT NULL CHECK (includes_transfer IN (0, 1)),
    hotel_id           TEXT NOT NULL REFERENCES hotels (hotel_id),
    notes              TEXT NOT NULL
);

CREATE TABLE tour_flights (
    tour_id    TEXT PRIMARY KEY REFERENCES tours (tour_id),
    flight_id  TEXT NOT NULL REFERENCES flights (flight_id),
    basis      TEXT NOT NULL CHECK (basis IN ('price_match', 'assumption'))
);

CREATE TABLE price_basis (
    group_id     TEXT PRIMARY KEY REFERENCES travel_groups (group_id),
    destination  TEXT NOT NULL,
    priced_for   INTEGER NOT NULL CHECK (priced_for >= 1)
);

CREATE VIEW v_flights AS
SELECT
    flight_id,
    origin_city,
    destination,
    price_rub,
    baggage_included,
    stops,
    departure_time,
    arrival_time,
    CASE WHEN arrival_time < departure_time THEN 1 ELSE 0 END AS arrival_day_offset,
    CASE WHEN stops = 0 THEN 1 ELSE 0 END AS is_direct,
    fare_type,
    notes,
    airline
FROM flights;

CREATE VIEW v_hotel_stays AS
SELECT
    g.group_id,
    h.hotel_id,
    h.name,
    h.stars,
    h.breakfast_included,
    h.free_cancellation,
    h.rating,
    h.notes,
    h.pool,
    h.sauna,
    h.air_conditioning,
    h.wifi,
    h.parking,
    h.beach,
    h.city_center,
    h.family_room,
    CAST(julianday(g.end_date) - julianday(g.start_date) AS INTEGER) AS nights,
    h.price_per_night_rub * CAST(julianday(g.end_date) - julianday(g.start_date) AS INTEGER) AS hotel_total_rub
FROM travel_groups AS g
JOIN hotels AS h ON h.destination = g.destination;

CREATE VIEW v_group_preferences AS
SELECT
    m.group_id,
    g.group_comment,
    m.traveler_id,
    m.role_in_group,
    t.age,
    t.citizenship,
    t.notes AS traveler_notes,
    p.preference_type,
    p.preference_value,
    p.comment AS preference_comment
FROM group_members AS m
JOIN travel_groups AS g ON g.group_id = m.group_id
JOIN travelers AS t ON t.traveler_id = m.traveler_id
LEFT JOIN traveler_preferences AS p ON p.traveler_id = m.traveler_id;

CREATE VIEW v_trip_options AS
SELECT
    g.group_id,
    f.flight_id,
    f.airline,
    h.hotel_id,
    h.name AS hotel_name,
    members.group_size,
    h.nights,
    f.price_rub AS flight_base_price_rub,
    basis.priced_for,
    CAST(ROUND(f.price_rub * 1.0 * members.group_size / basis.priced_for) AS INTEGER) AS flight_total_rub,
    h.hotel_total_rub,
    CAST(ROUND(f.price_rub * 1.0 * members.group_size / basis.priced_for) AS INTEGER)
        + h.hotel_total_rub AS total_price_rub,
    g.budget_rub,
    f.baggage_included,
    f.stops,
    f.departure_time,
    f.arrival_time,
    f.arrival_day_offset,
    h.stars,
    h.breakfast_included,
    h.free_cancellation,
    h.rating,
    h.pool,
    h.sauna,
    h.air_conditioning,
    h.wifi,
    h.parking,
    h.beach,
    h.city_center,
    h.family_room
FROM travel_groups AS g
JOIN (SELECT group_id, COUNT(*) AS group_size FROM group_members GROUP BY group_id) AS members
    ON members.group_id = g.group_id
JOIN price_basis AS basis ON basis.group_id = g.group_id
JOIN v_flights AS f ON f.origin_city = g.origin_city AND f.destination = g.destination
JOIN v_hotel_stays AS h ON h.group_id = g.group_id;
