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
    notes             TEXT NOT NULL
);

CREATE TABLE hotels (
    hotel_id             TEXT PRIMARY KEY,
    destination          TEXT NOT NULL,
    stars                INTEGER NOT NULL CHECK (stars BETWEEN 1 AND 5),
    price_per_night_rub  INTEGER NOT NULL CHECK (price_per_night_rub > 0),
    breakfast_included   INTEGER NOT NULL CHECK (breakfast_included IN (0, 1)),
    free_cancellation    INTEGER NOT NULL CHECK (free_cancellation IN (0, 1)),
    rating               REAL NOT NULL CHECK (rating BETWEEN 0 AND 10),
    notes                TEXT NOT NULL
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
    destination  TEXT PRIMARY KEY,
    group_id     TEXT NOT NULL REFERENCES travel_groups (group_id),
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
    fare_type,
    notes
FROM flights;
