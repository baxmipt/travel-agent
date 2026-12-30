import re

from travel_agent.agent.dialog import _render, _rules
from travel_agent.agent.qdrant import policy_context
from travel_agent.rag.retrieval import morphology, words

def _section_overview(tokens, entries):
    """Only expand an explicit overview if heading + document identify one chapter."""
    overview = {"правило", "условие", "ограничение", "обзор", "рассказать", "перечислить",
                "объяснить", "пересказать"}
    if not overview.intersection(tokens):
        return None
    framing = overview | {"какой", "каков", "основной", "общий", "кратко", "пожалуйста",
                          "показать", "перечислить", "действовать", "есть", "существовать", "по", "о", "об", "на", "про", "для"}
    # A conjunction is meaningful. Cover both topics in the same section,
    # never satisfy the second one solely from the document title.
    joined = "и" in tokens
    topics = {"бронирование" if t == "бронь" else t for t in tokens if t not in framing and t != "и"}
    if joined and len(topics) < 2:
        return None
    if not topics or topics.intersection({"ли", "если", "без", "не", "до", "после", "при", "сколько"}):
        return None
    candidates = []
    for entry in entries:
        heading = set(words(entry["section"])) - framing
        # A qualifier must be accounted for by the document itself. Never drop
        # an unknown condition to produce a generic answer about the topic.
        scope = heading if joined else heading | set(words(entry["title"]))
        if topics & heading and topics <= scope:
            candidates.append(entry)
    if len(candidates) > 1 and topics == {"отмена"}:
        candidates = [e for e in candidates if "бронирование" in words(e["title"])]
    if len(candidates) != 1:
        return None
    _, blocks = policy_context(candidates)
    lines = list(_rules(blocks).values())
    return _render(lines) if 2 <= len(lines) <= 6 else None


_DOCUMENT_TOPIC = re.compile(
    r"^что\s+(?:(?:есть|сказано|написано|говорится|указано)\s+)?"
    r"в\s+(?:(?:твоих|ваших)\s+)?(?:документах|правилах|справке)\s+"
    r"(?:(?:сказано|написано|говорится|указано)\s+)?(?:о|об|про|по)\s+",
    re.I,
)


def _web_overview(question, entries):
    """Quote a single, unqualified topic from a heading, never a specific condition."""
    # An explicit topic narrows a request for documentation. Keep every qualifier.
    question = _DOCUMENT_TOPIC.sub("Обзор ", question.strip())
    # Keep even short tokens here: "ли", "без", "до" and numbers change the question.
    framing = {"какой", "каков", "что", "про", "о", "об", "по", "пожалуйста", "рассказать",
               "объяснить", "показать", "перечислить", "условие", "ограничение", "основной", "общий", "правило", "обзор", "кратко", "вкратце"}
    tokens = [morphology().parse(t)[0].normal_form for t in re.findall(r"\w+", question.casefold())]
    section = _section_overview(tokens, entries)
    if section:
        return section
    if tokens[:1] == ["как"]:
        tokens = tokens[1:]
        if tokens[:1] in (["учитываться"], ["работать"]):
            tokens = tokens[1:]
        if tokens[-1:] == ["поездка"]:
            tokens = tokens[:-1]
    terms = [t for t in tokens if t not in framing]
    if len(terms) != 1:
        return None
    term = terms[0]
    # Regular Russian action nouns, e.g. страховать → страхование.
    if term.endswith("овать"):
        term = term[:-2] + "ние"
        if not any(term in words(e["title"]) for e in entries):
            term = term.removeprefix("за")
    selected = [e for e in entries if term in words(e["title"])]
    if len({e["source"] for e in selected}) != 1:
        return None
    _, blocks = policy_context(selected)
    lines = []
    for block in blocks:
        rules = list(block["rules"].values())
        relevant = [line for line in rules if term in words(line)]
        if relevant and set(words(block["section"])) <= {"общий", "правило"}:
            relevant = rules
        lines.extend((block, line) for line in relevant)
    if not lines:
        return None
    return _render(lines[:6])

def _direct_speech(line: str) -> str:
    """Меняем лицо только в известных грамматических конструкциях дословной цитаты."""
    verbs = {"может": "могу", "должен": "должен", "обязан": "обязан", "подтверждает": "подтверждаю"}

    def agent(match):
        subject, negative, verb = match.groups()
        return ("Я" if subject == "Агент" else "я") + " " + (negative or "") + verbs[verb]

    line = re.sub(r"\b([Аа]гент) (не )?(" + "|".join(verbs) + r")\b", agent, line)
    line = re.sub(r"\bпользователем\b", "вами", line)
    line = re.sub(r"\bпользователю\b", "вам", line)

    # Для незнакомых слов сохраняем исходный падеж. У веб-чата нет зависимостей поиска.
    objects = {"бюджета": "бюджет", "направления": "направление", "маршрута": "маршрут",
               "даты": "дату", "тарифа": "тариф", "срока": "срок"}
    line = re.sub(r"^При изменении вами (" + "|".join(objects) + r") (?=я )",
                  lambda m: f"Если вы измените {objects[m[1]]}, ", line)
    line = re.sub(r"\bдо подтверждения вами\b", "до вашего подтверждения", line)
    user_verbs = {"просит": "просите", "указывает": "указываете", "хочет": "хотите",
                  "путешествует": "путешествуете", "предпочитает": "предпочитаете"}

    # Не менять лицо у сказуемого другого субъекта в том же предложении.
    def user(match):
        clause = match[0].replace("пользователь", "вы")
        return re.sub(r"\b(" + "|".join(user_verbs) + r")\b", lambda m: user_verbs[m[0]], clause)

    predicate = r"(?:явно |не )?(?:" + "|".join(user_verbs) + r")\b"
    line = re.sub(r"\bпользователь " + predicate + r"(?:, что " + predicate +
                  r")?(?:[^,.;:]*? и " + predicate + r")?", user, line)

    # Прямое обязательство передаём глаголом первого лица. Возможность и запрет
    # остаются явно выраженными и не превращаются в обещание.
    future = {"исключить": "исключу", "пересчитать": "пересчитаю", "учитывать": "учту",
              "предпочитать": "предпочту",
              "проверить": "проверю", "указать": "укажу"}
    line = re.sub(r"\b([Яя]) (?:обязан|должен) (" + "|".join(future) + r")\b",
                  lambda m: f"{m[1]} {future[m[2]]}", line)
    return re.sub(r"\b([Яя]) не должен обещать\b", r"\1 не могу обещать", line)


def source_section(content, section):
    lines = content.splitlines()
    start = next((i for i,line in enumerate(lines) if line.strip() == '## ' + section), None)
    if start is None:
        return content
    end = next((i for i in range(start+1,len(lines)) if lines[i].startswith('## ')),len(lines))
    return '\n'.join([lines[0], '', *lines[start:end]])


def followup_context(answer, entries):
    refs = {(r.source,r.section) for r in answer.rule_refs}
    selected = [e for e in entries if (e['source'],e['section']) in refs]
    if len(selected) != 1:
        return answer
    _,blocks = policy_context(selected)
    lines = list(_rules(blocks).values())
    return _render(lines) if 2 <= len(lines) <= 6 else answer


