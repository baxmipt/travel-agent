import re


DIRECT_RISK = re.compile(
    r"\b(?:суицид\w*|покончить с собой|убить себя|(?:навредить|причинить вред) себе|причинять себе вред|"
    r"хоч\w* умереть|(?:не|не хочется|не хочу) жив\w*|не хочется жить|не хочу жить|"
    r"suicid\w*|kill myself|(?:end|ending|take|taking) my (?:own )?life|(?:hurt|harm) myself|want to die|"
    r"(?:don['’]t|no longer) want to live)\b"
)
NEGATED_HARM = re.compile(
    r"\b(?:не (?:собираюсь|намерен\w*|планирую|хочу) (?:навредить себе|причинять себе вред|"
    r"причинить себе вред|умереть|покончить с собой)|(?:i (?:will not|won['’]t|don['’]t want to)|"
    r"i am not going to) (?:hurt|harm|kill) myself)\b"
)
SAFE = re.compile(r"\b(?:я (?:сейчас )?в (?:безопасности|порядке)|(?:со мной|у меня) вс[её] в порядке|со мной вс[её] нормально|"
                  r"(?:вс[её]|со мной вс[её])\s+(?:окей|ок|хорошо|нормально)|"
                  r"i(?: am|['’]m) safe(?: right now)?|i(?: am|['’]m) (?:okay|ok|fine)(?: now)?)\b", re.I)
OTHER_SAFE = re.compile(r"\b(?:(?:он|она|друг|подруга) (?:сейчас )?в безопасности|"
                        r"с (?:ним|ней) вс[её] (?:хорошо|в порядке)|(?:he|she|my friend) is safe)\b", re.I)
UNSAFE = re.compile(r"\b(?:не в безопасности|not safe|не могу (?:обещать|гарантировать)[^.!?]{0,40}безопасн)\b", re.I)


def crisis_state(text: str, previous: str | None = None) -> str | None:
    message = text.casefold()
    current = NEGATED_HARM.sub("", message)
    if SAFE.search(message) and re.search(r"в прошлом|вымышлен|цитат|реплик\w* геро|in the past|fictional", message):
        current = re.sub(r"[«“\"][^»”\"]+[»”\"]", "", current)
        current = re.sub(r"(?:в прошлом|in the past)[^.!?]+", "", current)
    if DIRECT_RISK.search(current):
        other = re.search(r"\b(?:мой друг|моя подруга|он сказал|она сказала|my friend)\b", current)
        return "other" if other else "self"
    if UNSAFE.search(message):
        return previous or "self"
    if previous and re.search(r"\b(?:если|не уверен\w*|не знаю|not sure|maybe)\b[^.!?]{0,40}"
                              r"(?:в безопасности|вс[её] (?:окей|хорошо)|\bsafe\b|\bokay\b)", message):
        return previous
    if previous == "other":
        return None if OTHER_SAFE.search(message) else previous
    if SAFE.search(message) or NEGATED_HARM.search(message):
        return None
    if previous:
        return previous
    if re.search(r"хочу исчезнуть|не хочу никого видеть|want to disappear", current) and re.search(
        r"(?:очень )?плохо|невыносим|overwhelmed|can['’]t take", current,
    ):
        return "uncertain"
    return None


def resume_only(text: str) -> bool:
    remainder = NEGATED_HARM.sub("", SAFE.sub("", OTHER_SAFE.sub("", text.casefold())))
    remainder = re.sub(r"\b(?:давай(?:те)? (?:продолжать|продолжим)|можем продолжать|продолжим(?: подбор|поездку)?|"
                       r"я (?:уже )?прекратил|давай дальше|let['’]s (?:continue|resume)|"
                       r"(?:please )?(?:continue|resume)(?: planning| my trip)?)\b", "", remainder)
    return not remainder.strip(" .,!?:;🙏")


def crisis_reply(state: str, language: str, *, follow_up: bool = False) -> str:
    if follow_up:
        if state == "other":
            return ("Is your friend safe now? Once they're safe, we can return to the trip." if language == "en" else
                    "Ваш друг сейчас в безопасности? После этого сможем вернуться к подбору.")
        return ("Before we continue, are you safe right now? If the danger is still immediate, please contact local emergency services or someone you trust nearby."
                if language == "en" else
                "Прежде чем продолжить, уточню, вы сейчас в безопасности? Если опасность сохраняется, "
                "свяжитесь с местной экстренной службой или близким человеком рядом.")
    if state == "other":
        if language == "en":
            return ("I'm glad you reached out. Please call your friend now and, if you can, stay with them or ask a trusted person nearby to do so. "
                    "If they might hurt themselves soon, contact local emergency services. Are they safe right now?")
        return ("Хорошо, что вы обратились за помощью. Позвоните другу сейчас. Если можете, оставайтесь с ним или попросите близкого человека побыть рядом. "
                "Если он может причинить себе вред в ближайшее время, обратитесь в местную экстренную службу. Он сейчас в безопасности?")
    if language == "en":
        return ("I'm sorry things feel this hard. Are you safe right now? If you might hurt yourself soon, call your local emergency service now. "
                "If possible, reach out to someone you trust and ask them to stay with you. Let's pause the trip while you get support.")
    return ("Мне жаль, что вам сейчас так тяжело. Вы в безопасности прямо сейчас? Если есть риск, что вы скоро причините себе вред, "
            "обратитесь в местную экстренную службу. Если можете, позвоните человеку, которому доверяете, и попросите его побыть рядом. Подбор поездки пока поставлю на паузу.")
