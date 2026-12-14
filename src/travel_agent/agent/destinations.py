"""Справочник направлений: коды берутся из данных, а не хардкодятся в графе.

Ищется рядом с базой данных (TRAVEL_DB_PATH), затем в data/travelers.
Новый набор может приложить свой cities.csv (alias,code) в своей папке данных.
Если файла нет, трёхбуквенный код в запросе распознаётся как IATA без справочника.
"""

import csv
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CSV_DIR = ROOT / "data" / "travelers"


def data_dir() -> Path:
    """Папка данных: рядом с TRAVEL_DB_PATH, иначе дефолтная."""
    db_path = os.environ.get("TRAVEL_DB_PATH")
    if db_path:
        return Path(db_path).resolve().parent
    return DEFAULT_CSV_DIR


def _aliases_from(directory: Path) -> tuple[tuple[str, str], ...]:
    path = directory / "cities.csv"
    if not path.is_file():
        return ()
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return tuple((row["alias"].casefold(), row["code"].upper()) for row in rows if row.get("alias"))


def city_aliases(directory: Path | None = None) -> tuple[tuple[str, str], ...]:
    """Алиасы из папки данных и из дефолтной; данные приоритетнее."""
    directory = directory or data_dir()
    combined = list(_aliases_from(directory))
    if directory != DEFAULT_CSV_DIR:
        combined.extend(_aliases_from(DEFAULT_CSV_DIR))
    return tuple(combined)


def _normalize(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").replace("-", " ").split())


def _close(left: str, right: str, limit: int = 2) -> bool:
    """Строки близки: различие в пределах limit правок (расстояние Левенштейна)."""
    if abs(len(left) - len(right)) > limit:
        return False
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, start=1):
        current = [i]
        for j, char_right in enumerate(right, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (char_left != char_right),
            ))
        previous = current
    return previous[-1] <= limit


def destination_code(text: str, directory: Path | None = None) -> str | None:
    """Вернуть код направления из текста: IATA, алиас из данных или близкое название."""
    aliases = city_aliases(directory)
    codes = {code for _, code in aliases}
    for candidate in re.findall(r"\b[A-Za-z]{3}\b", text.upper()):
        if candidate in codes or not aliases:
            return candidate
    lowered = _normalize(text)
    for alias, code in aliases:
        if _normalize(alias) and _normalize(alias) in lowered:
            return code
    words = [word for word in re.findall(r"[a-zа-я]+", lowered) if len(word) >= 4]
    for word in words:
        for alias, code in aliases:
            alias_word = _normalize(alias)
            if " " not in alias_word and _close(word, alias_word):
                return code
    return None
