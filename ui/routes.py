"""Маршруты для свободной заявки. Вариант должен включать и рейс, и отель."""

import re
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from travel_agent.agent.destinations import city_aliases
from travel_agent.agent.trip_request import DESTINATIONS, ORIGINS
from travel_agent.db.build import DB_PATH
from travel_agent.db.tools import _connect


def _norm(name: str) -> str:
    return " ".join(name.casefold().replace("ё", "е").replace("-", " ").split())


_ORIGINS = {
    "Moscow": ("москвы", "москву", "мск"),
    "St Petersburg": ("санкт петербурга", "санкт", "петербург", "петербурга", "спб", "питер", "питера"),
}
_TRIP = re.compile(
    r"(?:(?:я|мы)\s+)?(?:(?:хочу|хотим|планирую|планируем)\s+)?"
    r"(?:(?:полететь|поехать|лечу|летим|поедем|вылет|перелёт|поездка)\s+)?", re.I
)


@dataclass(frozen=True)
class Routes:
    pairs: frozenset[tuple[str, str]]
    names: dict[str, str]
    aliases: dict[str, str]
    departures: dict[str, str]

    @classmethod
    def load(cls, db_path: Path = DB_PATH) -> "Routes":
        with closing(_connect(db_path)) as db:
            pairs = frozenset((origin, dest) for origin, dest in db.execute("""
                SELECT DISTINCT f.origin_city, f.destination FROM v_flights f
                WHERE EXISTS (SELECT 1 FROM hotels h WHERE h.destination = f.destination)
            """))
        names = dict(DESTINATIONS)
        aliases = {}
        for alias, code in city_aliases(Path(db_path).parent):
            aliases.setdefault(_norm(alias), code)
            names.setdefault(code, alias.title())
        departures = {}
        for origin, code in pairs:
            names.setdefault(code, code)
            departures[_norm(origin)] = origin
        for code, label in names.items():
            aliases.setdefault(_norm(label), code)
            aliases[_norm(code)] = code
        for origin, label in ORIGINS.items():
            for name in (origin, label, *_ORIGINS.get(origin, ())):
                departures.setdefault(_norm(name), origin)
        return cls(pairs, names, aliases, departures)

    def origins(self, destination: str | None = None) -> list[str]:
        return sorted({o for o, d in self.pairs if destination is None or d == destination},
                      key=self.origin_name)

    def destinations(self, origin: str | None = None) -> list[str]:
        return sorted({d for o, d in self.pairs if origin is None or o == origin},
                      key=self.destination_name)

    def origin_name(self, key: str) -> str:
        return ORIGINS.get(key, key)

    def destination_name(self, code: str) -> str:
        return self.names.get(code, code)

    def mentioned(self, text: str) -> dict:
        """Подстраховка извлечения кодов из длинной заявки. Только однозначные совпадения."""
        text = _norm(text)
        fields = {}
        for key, names in (("destination_code", self.aliases), ("origin_city", self.departures)):
            matches = {value for alias, value in names.items()
                       if alias and re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", text)}
            if len(matches) == 1 and not re.search(r"\b(?:не в|вместо|кроме|не из)\b", text):
                fields[key] = matches.pop()
        return fields

    def parse_city(self, text: str, pending: str | None) -> dict | None:
        """Только короткий ответ или однозначный маршрут. Сложные реплики разбирает модель."""
        text = _TRIP.sub("", text.strip().rstrip(".!"), count=1)
        origin = destination = None
        if match := re.fullmatch(r"из\s+(.+?)\s+(?:в|на)\s+(.+)", text, re.I):
            origin, destination = match.groups()
        elif match := re.fullmatch(r"(?:в|на)\s+(.+?)\s+из\s+(.+)", text, re.I):
            destination, origin = match.groups()
        elif match := re.fullmatch(r"из\s+(.+)", text, re.I):
            origin = match[1]
        elif match := re.fullmatch(r"(?:в|на)\s+(.+)", text, re.I):
            destination = match[1]
        else:
            key = _norm(text)
            if pending in ("origin_city", "confirm_origin") and key in self.departures:
                return {"origin_city": self.departures[key]}
            if key in self.aliases:
                return {"destination_code": self.aliases[key]}
            if key in self.departures and pending != "destination":
                return {"origin_city": self.departures[key]}
            return None

        fields = {}
        if origin:
            if _norm(origin) not in self.departures:
                return None
            fields["origin_city"] = self.departures[_norm(origin)]
        if destination:
            code = self.aliases.get(_norm(destination))
            if code is None:
                # Неизвестный топоним оставляем для явного отказа без подмены старым городом.
                if not re.fullmatch(r"[А-ЯЁA-Z][а-яёА-ЯЁa-zA-Z-]{2,48}", destination):
                    return None
                code = destination
            fields["destination_code"] = code
        return fields
