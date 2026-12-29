"""Checks for informational answers. No changes to selection or price calculation."""

import re
from decimal import Decimal
from difflib import SequenceMatcher

from travel_agent.agent.rules import (
    EARLY_DEPARTURE_BEFORE,
    LONG_LAYOVER_HOURS,
    NIGHT_FROM,
    NIGHT_TO,
    TOUR_PREMIUM_MAX,
    is_early,
    is_night,
)
from travel_agent.agent.schemas import AgentAnswer, RuleRef

NO_ANSWER = "В документах нет достаточных сведений для ответа."
CITATION = re.compile(r"\[\s*(\d{1,3}(?:\s*,\s*\d{1,3})*)\s*\]")
FACT = re.compile(r"\b[A-Z]{2}-\d+\b|\b\d+(?::\d{2}|[.,]\d+)?(?:\s*%|\b)")
PERCENT = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:%|процент\w*)", re.I)


def _facts(text: str) -> set[str]:
    without_markers = re.sub(r"(?m)^\s*\d{1,2}\.\s+", "", text)
    return {value.replace(" ", "").replace(",", ".") for value in FACT.findall(without_markers)}


def _tour_rule(entries: list[dict], limit: str) -> str | None:
    for entry in entries:
        for line in entry["text"].splitlines():
            if limit in line and "приоритет" in line and "трансфер" in line and "тур" in line:
                return (
                    "Пакетный тур приоритетен, если включает перелёт, отель и трансфер, "
                    f"а доплата к раздельной покупке составляет не более {limit} [{entry['rank']}]."
                )
    return None


def grounded_answer(raw: str, entries: list[dict]) -> tuple[AgentAnswer, str]:
    """Original validator retained for replaying the baseline experiment."""
    text = raw.strip()
    missing = AgentAnswer("info", decision_rationale=NO_ANSWER)
    if not text or not entries or text in ("NO_ANSWER", NO_ANSWER):
        return missing, "no_answer"

    ranks = {int(n) for group in CITATION.findall(text) for n in group.split(",")}
    plain = CITATION.sub("", text)
    if "[" in plain or "]" in plain or any(r < 1 or r > len(entries) for r in ranks):
        return missing, "invalid_citations"
    if not ranks:
        # A single short excerpt with the same explicit numbers can be quoted verbatim.
        # Never pass through unreferenced generated text.
        excerpt = entries[0]["text"].strip()
        if (len(entries) != 1 or "\n" in excerpt or not _facts(plain)
                or _facts(plain) != _facts(excerpt)):
            return missing, "invalid_citations"
        text, ranks, status = f"{excerpt} [1]", {1}, "extractive"
    else:
        status = "generated"

    cited = [entries[i - 1] for i in sorted(ranks)]
    normalized = PERCENT.sub(r"\1%", plain)
    facts = _facts(normalized)
    if facts - _facts("\n".join(entry["text"] for entry in cited)):
        return missing, "unsupported_facts"

    # Q-019: a valid number and a valid citation can still reverse the inequality.
    # For statements about the package premium, use the same upper bound as select_plan.
    limit = f"{TOUR_PREMIUM_MAX:.0%}"
    if limit in facts:
        rule = _tour_rule(cited, limit)
        if not rule:
            return missing, "unsupported_facts"
        # Preserve other supported conditions, replacing only the percentage sentence.
        parts = re.split(r"(?<=[.!?])\s+|\n+", text)
        parts = [p for p in parts if limit not in _facts(PERCENT.sub(r"\1%", p))]
        text = "\n".join([rule, *(p for p in parts if p.strip())])
        status = "tour_limit"

    refs = [RuleRef(e["source"], e.get("section") or "", e.get("document_id")) for e in entries]
    return AgentAnswer("info", decision_rationale=text, rule_refs=refs), status


_LABEL = re.compile(r"\[([a-zA-Z]{1,3})\]")
_CLOCK = re.compile(r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b")
_HOURS = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:час\w*|ч\b)")
_PREMIUM = re.compile(
    r"(?:дороже|наценк\w*|переплат\w*|доплат\w*)\s*(?:на\s+|ровно\s+)?(\d+(?:[.,]\d+)?)\s*%"
    r"|(?:на\s+)?(\d+(?:[.,]\d+)?)\s*%\s*дороже"
)

# A nearby time or percentage does not establish a fee, deadline or included service.
# Match the requested attribute against the *chosen clause*, not the whole context.
_ATTRIBUTES = (
    (r"сколько (?:руб|стоит)|во сколько обойд|стоимость услуг",
     r"\d+\s*(?:руб|₽|евро)|бесплатно\b|без доплат"),
    (r"размер (?:сбор|штраф|скидк)", r"(?:сбор|штраф|скидк).*\d+\s*(?:руб|₽|%|евро)"),
    (r"(?:за |через )?сколько (?:дн|сут|час|минут)|в какие сроки|срок действ",
     r"\d+\s*(?:дн|сут|час|минут|мес)|срок\w* (?:составля|отсутств|не указан)"),
    (r"такси", r"такси"),
    (r"питание (?:в аэропорту|при пересадке)|кто (?:оплатит|оплачивает)|за чей счет",
     r"оплачива|плательщик|за счет"),
    (r"килограмм|вес\w* (?:багаж|клад)|\bкг\b", r"килограмм|вес\w* (?:багаж|клад)|\bкг\b"),
    (r"сантиметр|габарит|\bсм\b", r"сантиметр|габарит|\bсм\b"),
    (r"предоплат|аванс", r"предоплат|аванс"),
)


def _normalize(text: str) -> str:
    return " ".join(text.lower().replace("ё", "е").strip(' \t«»".*–-').split())


def _match_quote(quote: str, label: str, rules: dict) -> tuple[dict, str] | None:
    """Recover a unique exact quote even if the model copied the wrong label.

    Near matches may only select their own labelled rule. We never forward the
    paraphrase. Even a removed negation must be restored from the original text.
    """
    fragment = _normalize(quote)
    if not fragment or label not in rules or "[" in fragment or "]" in fragment:
        return None
    matches = []
    for key, (entry, rule) in rules.items():
        sentences = re.split(r"(?<=[.!?])\s+", rule)
        if fragment in {_normalize(s) for s in [rule, *sentences]}:
            if key == label:
                return entry, rule
            matches.append((entry, rule))
    if len(matches) == 1:
        return matches[0]
    entry, rule = rules[label]
    if len(fragment) >= 24 and SequenceMatcher(None, fragment, _normalize(rule)).ratio() >= .80:
        return entry, rule
    return None


def _applicable(question: str, rule: str) -> bool:
    """Keep distinct policies apart even when their thresholds share a section."""
    q, text = _normalize(question), _normalize(rule)
    if any(re.search(asked, q) and not re.search(required, text) for asked, required in _ATTRIBUTES):
        return False
    if "стык" in q and "длительн" in q and not re.search(r"стык|пересад", text):
        return False
    # A preliminary option for an operator during escalation is not a preliminary booking.
    if ("предварительн" in text and "брон" in text
            and not re.search(r"брон|подтвер|соглас|окончательн", q)):
        return False
    if "кроват" in q and not re.search(r"кроват|номер|размещен", text):
        if not re.search(r"тариф|багаж|перелет", q):
            return False
    if "%" in text:
        if "багаж" in text:
            return bool(re.search(r"багаж|чемодан|кладь|рюкзак|тариф", q))
        if "прямой рейс" in text:
            return bool(re.search(r"прям|пересад|стыков|без останов|беспосад", q))
        if "тур" in text:
            return bool(re.search(r"\bтур\b|тур[ауые]|пакет|путевк|трансфер|сборк", q))
    if "при изменении состава" in text and "бюджет" in q and "состав" not in q:
        return False
    return True


def _render(question: str, rule: str) -> str:
    """Use user values only as operands. Bounds come from the cited rule and rules.py."""
    q = _normalize(question)
    text = _normalize(rule)
    times = _CLOCK.findall(q)
    if len(times) == 1 and not re.search(r"(?:после|до|раньше|позже)\s+" + times[0], q):
        time = times[0]
        if ("ранним вылетом" in text and EARLY_DEPARTURE_BEFORE in text
                and re.search(r"вылет|вылета|отправл|ранн", q)):
            verdict = "ранний" if is_early(time) else "не ранний"
            return f"Вылет в {time} {verdict}. {rule}"
        if ("ночным прилетом" in text and NIGHT_FROM in text and NIGHT_TO in text
                and re.search(r"прилет|прибы|приземл|ночн", q)):
            verdict = "ночной" if is_night(time) else "не ночной"
            return f"Прилёт в {time} {verdict}. {rule}"
    hours = _HOURS.findall(q)
    if (len(hours) == 1 and not re.search(r"(?:более|менее|дольше|до)\s+\d+", q)
            and "длинной пересадкой" in text
            and f"более {LONG_LAYOVER_HOURS} часов" in text and re.search(r"стык|пересад", q)):
        long = Decimal(hours[0].replace(",", ".")) > LONG_LAYOVER_HOURS
        prefix = "Пересадка считается длинной." if long else "Пересадка не считается длинной."
        return f"{prefix} {rule}"
    limit = f"{TOUR_PREMIUM_MAX:.0%}"
    if limit in rule and "приоритет" in text and "трансфер" in text and "тур" in text:
        prefix = ""
        amounts = [before or after for before, after in _PREMIUM.findall(q)]
        if (len(amounts) == 1 and len(PERCENT.findall(q)) == 1
                and not re.search(r"не дороже|не более|не менее|свыше|дешевле|до \d", q)):
            within = Decimal(amounts[0].replace(",", ".")) <= Decimal(str(TOUR_PREMIUM_MAX)) * 100
            verdict = "в пределах порога" if within else "выше порога"
            prefix = f"Доплата {amounts[0]}% {verdict}. "
        return (prefix + "Пакетный тур приоритетен при наличии перелёта, отеля и трансфера, "
                f"если доплата к раздельной покупке составляет не более {limit}"
                + (" и соблюдены ключевые ограничения" if "ограничен" in text else "") + ".")
    return rule


def policy_answer(question: str, raw: str, entries: list[dict]) -> tuple[AgentAnswer, str]:
    """Resolve the model's evidence selections to complete, cited policy statements."""
    missing = AgentAnswer("info", decision_rationale=NO_ANSWER)
    if not entries or not raw.strip() or "NO_ANSWER" in raw.upper() or raw.strip() == NO_ANSWER:
        return missing, "no_answer"
    if len(_LABEL.findall(raw)) > 4:
        return missing, "unverified_evidence"
    rules = {key: (entry, line) for entry in entries for key, line in entry["rules"].items()}
    if not _LABEL.search(raw):
        # A single-line source can be quoted directly if the explicit facts agree.
        if len(rules) == 1:
            source = entries[0]["text"].strip()
            plain = CITATION.sub("", raw)
            if ("[" not in plain and "]" not in plain and _facts(plain) == _facts(source)
                    and _facts(source) and all(g == "1" for g in CITATION.findall(raw))):
                raw = f"[A] {source}"
        if not _LABEL.search(raw):
            return missing, "invalid_citations"
    selected = []
    # Some completions escape a line break in the plain-text message. Decode
    # only a separator immediately before the next evidence label.
    raw = re.sub(r"\\n(?=\s*\[[a-zA-Z]{1,3}\])", "\n", raw)
    for line in raw.splitlines():
        labels = _LABEL.findall(line)
        if len(labels) != 1:
            continue
        match = _match_quote(_LABEL.sub("", line), labels[0].upper(), rules)
        if match and _applicable(question, match[1]) and match not in selected:
            selected.append(match)
    if not selected:
        return missing, "unverified_evidence"
    lines, seen = [], set()
    for entry, rule in selected:
        # A precise time interval supersedes the less specific "after" definition.
        if ("Ночным прилётом" in rule and NIGHT_TO not in rule
                and any("Ночным прилётом" in other and NIGHT_TO in other for _, other in selected)):
            continue
        claim = _render(question, rule)
        identity = "early" if "Ранним вылетом" in rule else claim
        if identity in seen:
            continue
        seen.add(identity)
        lines.append(f"{claim} [{entry['rank']}]")
    refs = [RuleRef(e["source"], e.get("section") or "", e.get("document_id")) for e in entries]
    return AgentAnswer("info", decision_rationale="\n".join(lines), rule_refs=refs), "verified"
