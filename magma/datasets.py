"""Контролируемые сложные задания и объективные проверки живого эксперимента."""
import json
import re

from .hard_code import CODE_DATA
from .hard_documents import DOC_DATA, QA_DATA


DATA = {"Z1": DOC_DATA, "Z2": CODE_DATA, "Z3": QA_DATA}


def get_tasks(task_key, split):
    return DATA[task_key][split]


def norm_value(value):
    s = str(value).strip().lower().replace("ё", "е")
    s = s.replace("°c", "c").replace("°с", "c").replace("н·м", "нм")
    s = s.replace(",", ".").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", "", s)


def parse_json_object(text):
    text = text.strip()
    match = re.search(r"```(?:json)?\s*(.*?)```", text, re.S | re.I)
    if match:
        text = match.group(1).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            obj = json.loads(text[start:end + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None


def structured_ok(text, task):
    obj = parse_json_object(text)
    if not obj:
        return False, "некорректный JSON"
    facts = obj.get("факты")
    sources = obj.get("источники")
    if not isinstance(facts, dict) or not isinstance(sources, list):
        return False, "нет фактов или источников"
    if set(facts) != set(task["expected"]):
        return False, "набор полей фактов не совпадает с требуемым"
    for key, expected in task["expected"].items():
        actual = facts.get(key)
        if actual is None or norm_value(expected) != norm_value(actual):
            return False, "поле %s: ожидалось %r, получено %r" % (key, expected, actual)
    if len(sources) != len(set(map(str, sources))) or set(map(str, sources)) != set(task.get("need", [task.get("source_id")])):
        return False, "неверный набор источников"
    if task["id"].startswith("Т1"):
        if len(str(obj.get("текст", "")).strip()) < 20:
            return False, "пустой текст раздела"
    return True, "ok"


def structured_feedback(text, task):
    """Диагностика структурированного ответа без раскрытия правильного значения.

    Используется как обратная связь контура исправления: сообщает, какие факты
    неверны и какие источники лишние или отсутствуют, но не подставляет ответ.
    """
    obj = parse_json_object(text)
    if not obj:
        return "некорректный JSON: исправь формат ответа"
    facts = obj.get("факты")
    sources = obj.get("источники")
    notes = []
    if not isinstance(facts, dict):
        notes.append("отсутствует объект «факты»")
    else:
        if set(facts) != set(task["expected"]):
            missing_fields = sorted(set(task["expected"]) - set(facts))
            extra_fields = sorted(set(facts) - set(task["expected"]))
            if missing_fields:
                notes.append("не заполнены поля: " + ", ".join(missing_fields))
            if extra_fields:
                notes.append("лишние поля: " + ", ".join(extra_fields))
        for key, expected in task["expected"].items():
            actual = facts.get(key)
            if actual is None:
                continue
            if norm_value(expected) != norm_value(actual):
                notes.append("значение факта «%s» не совпадает с действующим документом" % key)
    if not isinstance(sources, list):
        notes.append("отсутствует список «источники»")
    else:
        unique_sources = list(map(str, sources))
        if len(unique_sources) != len(set(unique_sources)):
            notes.append("в источниках есть повторы")
        declared = set(unique_sources)
        required = set(task.get("need", [task.get("source_id")]))
        for source in sorted(declared - required):
            notes.append("источник %s лишний или не подтверждает обязательный набор" % source)
        missing_sources = sorted(required - declared)
        if missing_sources:
            notes.append("не указаны действующие источники: " + ", ".join(missing_sources))
    if task["id"].startswith("Т1") and len(str(obj.get("текст", "")).strip()) < 20:
        notes.append("текст раздела пустой или слишком короткий")
    return "; ".join(notes) if notes else "ok"
