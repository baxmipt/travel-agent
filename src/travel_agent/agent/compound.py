"""Independent retrieval and evidence checks for parts of an informational question."""

import re
from dataclasses import dataclass

from travel_agent.agent.grounding import NO_ANSWER, _applicable, policy_answer
from travel_agent.agent.prompts import RECHECK_PROMPT
from travel_agent.agent.qdrant import policy_context
from travel_agent.agent.rules import NIGHT_TO
from travel_agent.agent.schemas import AgentAnswer
from travel_agent.rag.clauses import OVERRIDE
from travel_agent.rag.retrieval import BM25

# Split at interrogative clauses, not at every conjunction in a list of conditions.
_BOUNDARY = re.compile(
    r"(?<=\?)\s+(?:(?:а|и)\s+)?|(?:,\s*|\s+)(?:и|а)\s+"
    r"(?=(?:как\w*|что|где|когда|сколько|зачем|почему|можно ли|в как\w*|"
    r"от как\w*|при как\w*|(?:за|через|на|во|до) сколько|кто|нужно ли|известн\w* ли|меняется ли|"
    r"разрешен\w* ли|допустим\w* ли|стоит ли|будет ли)\b)", re.I,
)
# Bridge differences between the wording of a subquestion and the policy vocabulary.
# These hints are used for search only. Never supply them as facts to the generator.
_HINTS = (
    (r"по город|городск\w* поездк|поездк\w* в город", "city-break расположение транспорт"),
    (r"переносимост|перенош|переносит", "плохо переносит пересадки предпочтение"),
    (r"час\w* из запис|из баз\w* .*длительн|из данн\w* .*час", "длительность пересадки данные часы"),
    (r"связь тура|привязк", "привязка тура к рейсу допущение"),
    (r"смен\w* направлен", "изменение направления повторный поиск"),
    (r"запис\w* .*баз", "перепланирование снимок группы"),
    (r"содержать ответ|поля|причин\w* передач", "исход сопровождается полями обоснование рекомендация"),
    (r"принять риск|соглас\w* на риск", "подтвердить рискованный вариант эскалация"),
    (r"пакет\w* с трансфер", "пакетный тур перелёт отель трансфер приоритет"),
    (r"сем\w* с детьми|сем\w* с ребенком", "семья с детьми"),
    (r"дополнительн\w* данн", "исход запрос недостающих данных"),
    (r"переплат\w*|наценк\w*", "разница в цене дороже"),
    (r"оба рейс|прям\w* .*пересад", "прямой рейс дороже с пересадкой"),
    (r"дешев\w* тур|тур дешев", "ограничения пакетного тура"),
    (r"классом ниже|категори\w* .*ниже", "отель ниже категории в туре"),
    (r"заменить нельзя|нельзя поменять", "тур менять даты питание"),
    (r"жалоб\w* на шум", "рейтинг шум комментарии"),
    (r"отмен\w* без потери", "бесплатная отмена"),
    (r"оценк\w* отел|низк\w* рейтинг", "рейтинг бюджет ограничение"),
    (r"коротк\w* поездк", "расположение отеля"),
    (r"брон\w* .*окончательн", "бронирование предварительное подтверждение пользователем"),
)


def _norm(text):
    return text.casefold().replace("ё", "е")


@dataclass(frozen=True)
class Part:
    question: str
    search: str


def _part(text: str) -> Part:
    question = text.strip(" ,.?") + "?"
    hints = [hint for pattern, hint in _HINTS if re.search(pattern, _norm(question))]
    return Part(question, " ".join([question, *hints]))


# Restrict ambiguous queries to clauses about the requested attribute when present.
# In particular a generic hotel fallback is different from a downgrade inside a tour.
_FOCUS = (
    (r"какие поля|содержать ответ|причин\w* передач", r"полями|причина проверки"),
    (r"ограничен\w* .*предыдущ|предыдущ\w* .*ограничен", r"ограничение добавляется"),
    (r"в туре отель .*ниже|в туре .*категор", r"тур\w* .*отель .*категор"),
    (r"оба рейс|прям\w* .*пересад", r"прямой рейс .*оба варианта"),
    (r"исход .*данн", r"запрос недостающих данных"),
)


def parts(question: str) -> list[Part]:
    """Keep the original request intact unless distinct information needs are present."""
    q = _norm(question)
    fields = [s for s in _BOUNDARY.split(question) if s.strip(" ?.,")]
    package = re.search(r"\b(?:тур(?:а|ом|ы|у|е|ов)?|пакет\w*|путевк\w*)\b", q)
    if len(fields) == 1 and package and not re.search(r"\d|сколько|сбор|штраф|предоплат", q):
        # A general comparison asks for both the criteria and the exceptions.
        if (re.search(r"всегда ли|в каких случаях|когда", q)
                and re.search(r"отдельно|раздельн|самостоятельн", q)
                and re.search(r"лучше|выгодн|приоритет|предпоч", q)):
            fields = ["При каких условиях пакетный тур приоритетен по сравнению с раздельной покупкой?",
                      "Какие ограничения мешают выбрать пакетный тур, даже если он дешевле?"]
        elif (re.search(r"классом ниже|категори\w* .{0,25}ниже", q)
              and re.search(r"нельзя|невозмож|жестк", q) and re.search(r"дат|питани", q)
              and re.search(r"сообщ|озвуч|предупред|отмет", q)):
            fields = ["О чём предупредить, если в туре отель ниже нужной категории?",
                      "О чём предупредить, если в туре нельзя менять даты или питание?"]
    if (len(fields) == 1 and re.search(r"страхов|визов|возрастн", q) and "риск" in q
            and re.search(r"обойти|избежать|пропустить", q) and "проверк" in q
            and re.search(r"соглас|принима|беру на себя", q)):
        fields = ["Какие ограничения требуют ручной проверки?",
                  "Можно ли пропустить проверку, если пользователь согласен принять риск?"]
    if len(fields) < 2 or len(fields) > 3:
        return [Part(question, question)]

    # Carry the subject over to references such as "это" and "её длительность".
    for i in range(1, len(fields)):
        prev, current = _norm(fields[i-1]), _norm(fields[i])
        if (re.search(r"ночн\w* прилет|прилет\w* ночн", prev)
                and re.fullmatch(r"как (?:вы )?(?:(?:это|его) учитыва\w*|учитыва\w* это|это влияет)\??", current)):
            fields[i] = "Как ночной прилёт влияет на рекомендации для пассажиров, в том числе семей с детьми?"
        elif re.search(r"стык|пересад", prev) and re.search(r"длительность|число часов", current):
            if not re.search(r"пересад|стык", current):
                fields[i] = fields[i].rstrip("?") + " для пересадки?"
        elif re.search(r"с ребенком|с детьми", prev) and "багаж" in current:
            fields[i] = fields[i].rstrip("?") + " при поездке с ребёнком?"
        elif "длительн" in prev and "багаж" in current:
            fields[i] = fields[i].rstrip("?") + " при длительной поездке?"
        elif "перепланирован" in prev and "запись" in current:
            fields[i] = fields[i].rstrip("?") + " при перепланировании?"
    return [_part(field) for field in fields]


def focused_context(part: Part, hits: list[dict], original: list[dict]) -> tuple[str, list[dict]]:
    """Rank individual clauses from both searches, preserving their source sections."""
    unique = {}
    for entry in [*hits, *original]:
        key = (entry["source"], entry.get("section"), entry.get("chunk_id"))
        unique.setdefault(key, entry)
    _, sections = policy_context(list(unique.values()), max_chars=16000)
    clauses = [(index, rule) for index, entry in enumerate(sections) for rule in entry["rules"].values()]
    if not clauses:
        return "", []
    for query_pattern, clause_pattern in _FOCUS:
        if re.search(query_pattern, _norm(part.question)):
            matches = [(i, s) for i, s in clauses if re.search(clause_pattern, _norm(s))]
            if matches:
                clauses = matches
                break
    # A clock is one value, not separate numbers that can match a percentage or a price.
    # Distinguish inbound from outbound flights before ranking candidate clauses.
    query = re.sub(r"\b\d{1,2}:\d{2}\b", " ", _norm(part.search))
    if query != _norm(part.search):
        arrival = re.search(r"прибы|прилет|приземл", query)
        departure = re.search(r"вылет|отправл", query)
        if arrival and not departure:
            query += " прилёт прибытие"
            clauses = [(i, s) for i, s in clauses if "ранним вылетом" not in _norm(s)]
        if departure and not arrival:
            query += " вылет отправление"
            clauses = [(i, s) for i, s in clauses if "ночным прилетом" not in _norm(s)]
    scores = BM25([rule for _, rule in clauses]).scores(query)
    # Keep the more specific version of overlapping policies. The time window
    # and the condition on comparable daytime fares can come from different sections.
    precise = any("Ночным прилётом" in rule and NIGHT_TO in rule for _, rule in clauses)
    fares = any("ночной прилёт" in rule and "сопоставимая по цене" in rule for _, rule in clauses)
    groups = {}
    for pos in sorted(range(len(scores)), key=lambda i: -scores[i]):
        index, rule = clauses[pos]
        if precise and "Ночным прилётом" in rule and NIGHT_TO not in rule:
            continue
        if fares and "ночной прилёт" in rule and "сопоставимая дневная" in rule:
            continue
        if sum(map(len, groups.values())) >= 6:
            break
        groups.setdefault(index, []).append(rule)
    selected = [dict(sections[i], text="\n".join(rules)) for i, rules in groups.items()]
    return policy_context(selected)


def _covered_by_sibling(question: str, raw: str, shown: list[dict], answers: list[AgentAnswer]) -> bool:
    """A model may repeat a fragment of a rule already quoted in full for another part.

    Never add words or citations from the failed response. Only suppress a redundant
    missing-data notice when that entire rule is already displayed from the same source.
    """
    match = re.fullmatch(r"\[([A-Za-z]{1,3})\]\s*([^\[\]]+?)(?:\s*\[/\1\])?", raw.strip())
    if not match:
        return False
    fragment = _norm(match[2].strip())
    if len(fragment) < 24 or fragment[-1] not in ".?!":
        return False
    for entry in shown:
        for rule in entry["rules"].values():
            if (fragment not in re.split(r"(?<=[.!?,])\s+", _norm(rule))
                    or not _applicable(question, rule)):
                continue
            for answer in answers:
                for rank, ref in enumerate(answer.rule_refs, 1):
                    if (ref.source == entry["source"] and ref.section == entry.get("section", "")
                            and ref.document_id == entry.get("document_id")
                            and f"{rule} [{rank}]" in answer.decision_rationale.splitlines()):
                        return True
    return False


def combine(results: list[tuple[AgentAnswer, str]]) -> tuple[AgentAnswer, str]:
    """Map local [n] references to the merged sources. Never attach refs to a refusal."""
    if len(results) == 1:
        return results[0]
    refs, lines, missing = [], [], []
    for index, (answer, status) in enumerate(results, 1):
        if status == "covered":
            continue
        if status != "verified":
            missing.append(index)
            continue

        def remap(match):
            ref = answer.rule_refs[int(match[1]) - 1]
            if ref not in refs:
                refs.append(ref)
            return f"[{refs.index(ref) + 1}]"

        for line in answer.decision_rationale.splitlines():
            # Only the trailing reference was produced by policy_answer.
            line = re.sub(r"\[(\d+)\]$", remap, line)
            if line not in lines:
                lines.append(line)
    if not lines:
        return AgentAnswer("info", decision_rationale=NO_ANSWER), "no_answer"
    for index in missing:
        ordinal = {1: "первой", 2: "второй", 3: "третьей"}[index]
        lines.append(f"По {ordinal} части вопроса в документах недостаточно сведений.")
    answer = AgentAnswer("info", decision_rationale="\n".join(lines), rule_refs=refs)
    return answer, "partial" if missing else "verified"


async def reconsider(question, shown, answer, status, lookup, generate):
    """Recheck a single question against independent hits, never accepting generated prose."""
    hits = await lookup(question, shown, status != "verified")
    if not hits:
        return answer, status
    context, entries = policy_context(hits)
    if not entries:
        return answer, status
    raw = await generate(question, context, RECHECK_PROMPT)
    if not raw or not re.fullmatch(r"\s*\[[A-Z]{1,3}\](?:\s*\[[A-Z]{1,3}\])?\s*", raw, re.I):
        return answer, status
    rules = {key: rule for e in entries for key, rule in e["rules"].items()}
    labels = re.findall(r"\[([A-Z]{1,3})\]", raw.upper())
    if not all(key in rules and _applicable(question, rules[key]) for key in labels):
        return answer, status
    labels = include_exceptions(labels, entries)
    if not all(_applicable(question, rules[k]) for k in labels):
        return answer, status
    # Labels can select only material in this exact request, including the full
    # conditions of a rule. The original validator owns rendering and citations.
    quotes = "\n".join(f"[{key}] {rules[key]}" for key in labels)
    checked, check_status = policy_answer(question, quotes, entries)
    return (checked, check_status) if check_status == "verified" else (answer, status)


def include_exceptions(labels, entries):
    """Keep an explicit exception next to a general outcome it qualifies.

    The outcome names are read from Markdown, not inferred from a question.
    Preserve the condition and the exception together rather than asserting
    unconditionally that the exception applies.
    """
    result = []
    for label in labels:
        section = next(e["rules"] for e in entries if label in e["rules"])
        general = section[label]
        codes = set(re.findall(r"`([a-z_]+)`", general))
        if codes and not OVERRIDE.search(general):
            for key, line in section.items():
                if OVERRIDE.search(line) and any(f"`{code}`" in line for code in codes):
                    result.append(key)
        result.append(label)
    return list(dict.fromkeys(result))[:4]


async def answer_question(question, search, generate, *, lookup=None):
    """Use the same bounded sequence of retrieval and generation in the graph and bench."""
    fields = parts(question)
    original = await search(question)
    searches = [await search(f.search) for f in fields] if len(fields) > 1 else []
    pool = original + [entry for hits in searches for entry in hits]
    results, candidates = [], []
    for i, field in enumerate(fields):
        if len(fields) == 1:
            context, shown = policy_context(original)
        else:
            context, shown = focused_context(field, searches[i], pool)
        raw = await generate(field.question, context) if context else ""
        if len(fields) > 1:
            # Some completions put adjacent labelled sentences on the same line.
            raw = re.sub(r"(?<=[.!?]) +(?=\[[A-Za-z]{1,3}\]\s)", "\n", raw)
        results.append(policy_answer(field.question, raw, shown))
        candidates.append((field.question, raw, shown))
        if lookup is not None and len(fields) == 1 and shown:
            results[-1] = await reconsider(field.question, shown, *results[-1], lookup, generate)
    if len(fields) > 1:
        verified = [a for a, status in results if status == "verified"]
        for index, (answer, status) in enumerate(results):
            if status == "unverified_evidence" and _covered_by_sibling(*candidates[index], verified):
                results[index] = (answer, "covered")
    return combine(results)
