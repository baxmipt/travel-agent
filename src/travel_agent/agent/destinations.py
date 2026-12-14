"""Справочник направлений: коды берутся из данных, а не хардкодятся в графе.

Новый набор может приложить свой cities.csv (alias,code) рядом с CSV данных.
Если файла нет, используется набор по умолчанию, а трёхбуквенный код в запросе
распознаётся как IATA без справочника.
"""

import csv
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CSV_DIR = ROOT / "data" / "travelers"


@lru_cache(maxsize=8)
def city_aliases(csv_dir: Path = DEFAULT_CSV_DIR) -> tuple[tuple[str, str], ...]:
    path = Path(csv_dir) / "cities.csv"
    if not path.is_file():
        return ()
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return tuple((row["alias"].casefold(), row["code"].upper()) for row in rows if row.get("alias"))


def known_codes(csv_dir: Path = DEFAULT_CSV_DIR) -> set[str]:
    return {code for _, code in city_aliases(csv_dir)}


def destination_code(text: str, csv_dir: Path = DEFAULT_CSV_DIR) -> str | None:
    """Вернуть код направления из текста: явный IATA, алиас из данных или None."""
    aliases = city_aliases(csv_dir)
    codes = {code for _, code in aliases}
    for candidate in re.findall(r"\b[A-Za-z]{3}\b", text.upper()):
        if candidate in codes or not aliases:
            return candidate
    lowered = text.casefold()
    for alias, code in aliases:
        if alias in lowered:
            return code
    return None
