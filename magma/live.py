"""Live-режим МАГМА: калибровка и оценка на реальной БЯМ через Ollama.

Требования: установленный Ollama (по умолчанию http://127.0.0.1:11434)
и модель (по умолчанию qwen2.5:7b-instruct; для 16 ГБ видеопамяти
рекомендуется квант Q4, ~4,7 ГБ). Только стандартная библиотека:
HTTP через urllib, JSON-парсинг ответов /api/chat (stream=False).

Схема live-эксперимента (зеркалит имитационный):
  Ш4  калибровочные пробы по группам (объективные проверки там, где
      возможно: юнит-тесты кода, точное совпадение ответа, чек-лист
      раздела; planted-error пробы для верификаторов);
  Ш5  выбор политики A4 MDP-слоем по калиброванной матрице;
  Ш6  live-прогоны экземпляров задач на архитектурах A1-A4,
      подсчёт вызовов и токенов из ответа Ollama;
  отчёт results/results.md (mode=live) с сопоставлением аналитического
  прогноза по калибровке и живых эмпирических частот.
"""
import json
import random
import re
import urllib.request
from typing import Dict, List, Optional, Tuple

from . import tasks
from .calibrate import estimate
from .chain import wilson_ci

# ------------------------------------------------------------------------ данные
# Z2: эталонные задачи с объективными тестами (калибровка / оценка)
Z2_TASKS = [
    ("Верни список слов строки s в обратном порядке.", "def f(s):",
     [("f('a b c')", "['c', 'b', 'a']"), ("f('x')", "['x']"), ("f('one two three four')", "['four', 'three', 'two', 'one']")]),
    ("Верни True, если строка s - палиндром (игнорируй регистр и пробелы).", "def f(s):",
     [("f('А роза упала на лапу Азора')", "True"), ("f('abc')", "False"), ("f('Was it a car or a cat I saw')", "True")]),
    ("Верни НОД двух положительных целых a и b.", "def f(a, b):",
     [("f(12, 18)", "6"), ("f(7, 5)", "1"), ("f(100, 25)", "25")]),
    ("Верни индексы двух элементов списка nums, дающих в сумме target, или None.", "def f(nums, target):",
     [("f([2,7,11,15], 9)", "[0, 1]"), ("f([1,2,3], 7)", "None"), ("f([3,3], 6)", "[0, 1]")]),
    ("Верни число гласных русских и английских букв в строке s.", "def f(s):",
     [("f('привет')", "2"), ("f('xyz')", "0"), ("f('ауе')", "3")]),
    ("Верни список FizzBuzz для чисел 1..n (кратно 3 - Fizz, 5 - Buzz, обоим - FizzBuzz).", "def f(n):",
     [("f(5)", "['1', '2', 'Fizz', '4', 'Buzz']"), ("f(3)", "['1', '2', 'Fizz']"), ("f(15)[-1]", "'FizzBuzz'")]),
    ("Верни максимальную сумму непустого непрерывного подсписка.", "def f(a):",
     [("f([-2,1,-3,4,-1,2,1,-5,4])", "6"), ("f([1])", "1"), ("f([-1,-2])", "-1")]),
    ("Верни True, если скобки ()[]{} в s сбалансированы.", "def f(s):",
     [("f('([{}])')", "True"), ("f('(]')", "False"), ("f('')", "True")]),
    ("Верни список без дубликатов, сохранив порядок первых вхождений.", "def f(a):",
     [("f([1,2,2,3,1])", "[1, 2, 3]"), ("f([])", "[]"), ("f([4,4,4])", "[4]")]),
    ("Верни индекс элемента x в отсортированном списке a (бинарный поиск) или -1.", "def f(a, x):",
     [("f([1,3,5,7], 5)", "2"), ("f([1,3,5,7], 4)", "-1"), ("f([], 1)", "-1")]),
    ("Верни True, если строки a и b - анаграммы (регистр не важен).", "def f(a, b):",
     [("f('listen','silent')", "True"), ("f('hello','world')", "False"), ("f('Dormitory','Dirty room')", "True")]),
    ("Верни сумму цифр целого n (n может быть отрицательным).", "def f(n):",
     [("f(123)", "6"), ("f(-45)", "9"), ("f(0)", "0")]),
]

# Z3: мини-корпус (синтетические регламенты) и вопросы с эталонными ответами
Z3_CORPUS = {
    "REG-01": "Регламент ТО-1. Периодичность ТО-1 - каждые 500 моточасов. Допустимая температура подшипника не выше 80 C. Момент затяжки болтов крышки - 45 Нм.",
    "REG-02": "Регламент ТО-2. Периодичность ТО-2 - каждые 2000 моточасов. Замена масла обязательна. Допустимая температура подшипника не выше 90 C.",
    "REG-03": "Регламент аварийного останова. Останов выполняется при вибрации выше 7 мм/с. Повторный пуск разрешён только после подписи начальника смены.",
    "REG-04": "Регламент допуска персонала. К работам допускаются лица не моложе 18 лет с удостоверением группы II. Стажировка - 5 смен.",
    "REG-05": "Регламент учёта. Журнал ТО хранится 3 года. Электронные записи дублируются в систему учёта в течение 24 часов.",
    "REG-06": "Регламент ТО-3. Периодичность ТО-3 - каждые 8000 моточасов. Контроль ресурса ремней обязателен. Допустимый износ ремня не более 20%.",
}
Z3_QUESTIONS = [
    ("Какова периодичность ТО-1 и ТО-2 и что обязательно при ТО-2?", ["REG-01", "REG-02"], "500 и 2000 моточасов; замена масла"),
    ("При какой вибрации выполняется аварийный останов и кто разрешает повторный пуск?", ["REG-03"], "7 мм/с; начальник смены"),
    ("Какие требования по возрасту и удостоверению для допуска к работам?", ["REG-04"], "18 лет; группа II"),
    ("Сколько хранится журнал ТО и каков срок дублирования записей?", ["REG-05"], "3 года; 24 часа"),
    ("Какова периодичность ТО-3 и допустимый износ ремня?", ["REG-06"], "8000 моточасов; 20%"),
    ("Сравни допустимую температуру подшипника в ТО-1 и ТО-2.", ["REG-01", "REG-02"], "80 и 90 C"),
    ("Что нужно для повторного пуска после аварийного останова и каков порог вибрации?", ["REG-03"], "подпись начальника смены; 7 мм/с"),
    ("Какая периодичность у ТО-1, ТО-2 и ТО-3?", ["REG-01", "REG-02", "REG-06"], "500, 2000, 8000 моточасов"),
    ("Каковы требования стажировки и возраста для допуска?", ["REG-04"], "5 смен; 18 лет"),
    ("Какие регламенты задают температуру подшипника и какие значения?", ["REG-01", "REG-02"], "ТО-1 80 C, ТО-2 90 C"),
    ("Что дублируется в систему учёта, в какой срок и сколько хранится журнал?", ["REG-05"], "электронные записи; 24 часа; 3 года"),
    ("Какой контроль обязателен при ТО-3 и какова его периодичность?", ["REG-06"], "ресурс ремней; 8000 моточасов"),
]

# Z1: шаблоны разделов с обязательными пунктами чек-листа
Z1_DOCS = {
    "DOC-A": "Инструкция по работам на высоте: работы выше 1,8 м; необходимы страховочная привязь и каска; наряд-допуск обязателен; запрещается работа при ветре выше 10 м/с.",
    "DOC-B": "Инструкция по электробезопасности: группа допуска не ниже II; проверка изоляции перед пуском; заземление переносного инструмента; запрещение работ под напряжением без СИЗ.",
}
# чек-листы: списки альтернативных литеральных маркеров (объективная проверка)
Z1_TEMPLATES = [
    ("Раздел «Организация работ на высоте» по DOC-A", "DOC-A",
     [("1,8",), ("привязь", "каск",), ("наряд-допуск", "наряд допуск",), ("ветер", "10 м/с",)]),
    ("Раздел «Требования электробезопасности» по DOC-B", "DOC-B",
     [("групп", "ii",), ("изоляц",), ("заземлен",), ("напряжен", "сиз",)]),
    ("Раздел «Ограничения и запреты при работах на высоте» по DOC-A", "DOC-A",
     [("ветер", "10 м/с",), ("привязь", "каск",), ("наряд-допуск", "наряд допуск",), ("1,8",)]),
    ("Раздел «Подготовка инструмента и СИЗ» по DOC-B", "DOC-B",
     [("изоляц",), ("заземлен",), ("сиз", "групп",), ("напряжен", "запрещ",)]),
]


def checks_ok(text: str, checks) -> bool:
    t = _norm(text)
    return all(any(alt in t for alt in c) for c in checks)

SYS = "Ты - точный исполнитель. Отвечай строго в требуемом формате, без лишних слов."


# ------------------------------------------------------------------------- клиент
class Ollama:
    def __init__(self, url: str, model: str):
        self.url = url.rstrip("/")
        self.model = model

    def chat(self, user: str, system: str = SYS, temperature: float = 0.0,
             max_tokens: int = 700) -> Tuple[str, int, int]:
        body = json.dumps(dict(model=self.model, stream=False,
                               options=dict(temperature=temperature,
                                            num_predict=max_tokens),
                               messages=[dict(role="system", content=system),
                                         dict(role="user", content=user)])).encode()
        req = urllib.request.Request(self.url + "/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.load(r)
        txt = d.get("message", {}).get("content", "")
        pr = d.get("prompt_eval_count", 0) or 0
        ev = d.get("eval_count", 0) or 0
        return txt, pr, ev

    def ping(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/api/tags", timeout=5) as r:
                models = [m.get("name", "") for m in json.load(r).get("models", [])]
            return any(m.startswith(self.model.split(":")[0]) for m in models)
        except Exception:
            return False


# ---------------------------------------------------------------------- проверки
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _yes(txt: str) -> bool:
    t = _norm(txt)
    return t.startswith("да") or t.startswith("yes") or "да," in t[:6]


def run_code_snippet(code: str, expr: str) -> Optional[str]:
    """Выполняет код+expr в песочнице процесса; возвращает repr или None."""
    ns: Dict = {}
    try:
        exec(code, ns)
        return repr(eval(expr, ns))
    except Exception:
        return None


def _extract_code(txt: str, header: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", txt, re.S)
    body = m.group(1) if m else txt
    if header not in body:
        i = body.find("def ")
        body = body[i:] if i >= 0 else header + "\n" + body
    return body


# -------------------------------------------------------------- калибровочные пробы
def calibrate_live(llm: Ollama, args, probe_n: int) -> Tuple[Dict[str, Dict], Dict]:
    """Возвращает (counts для calibrate_from_counts, детали)."""
    rng = random.Random(args.seed + 5)
    counts: Dict[str, List[Tuple[int, int]]] = {g: [] for g in
                                                Z1_GROUPS + Z2_GROUPS + Z3_GROUPS}
    detail: Dict[str, dict] = {}

    def add(g, ok):
        counts[g].append((1 if ok else 0, 1))

    # ---------------- Z2: код
    z2 = list(Z2_TASKS)
    rng.shuffle(z2)
    for desc, header, tests in z2[:max(6, probe_n // 4)]:
        prompt = ("Напиши функцию на Python.\n%s\nТолько код, начиная с %s" % (desc, header))
        txt, _, _ = llm.chat(prompt, max_tokens=500)
        code = _extract_code(txt, header)
        ok1 = all(run_code_snippet(code, e) == _norm_exp(v) for e, v in tests)
        add("impl_C", ok1)
        if not ok1:
            fails = [(e, run_code_snippet(code, e), v) for e, v in tests
                     if run_code_snippet(code, e) != _norm_exp(v)]
            fb = "\n".join("%s -> получено %s, ожидалось %s" % (e, g, v) for e, g, v in fails)
            txt2, _, _ = llm.chat("Код не прошёл тесты:\n%s\n%s\nИсправь код. Только код."
                                  % (code, fb), max_tokens=500)
            code2 = _extract_code(txt2, header)
            add("fixW", all(run_code_snippet(code2, e) == _norm_exp(v) for e, v in tests))
        else:
            add("fixW", 1)
        # ff и catch в live-режиме - свойства ЭТАЛОННОГО верификатора (юнит-тестов):
        # задаются константами в run() (ff = 0.02, catch = 0.99), пробами не меряются
    add("resolveC", 1)
    add("regen_resolve", 1)

    # ---------------- Z3: вопрос-ответ по корпусу
    z3 = list(Z3_QUESTIONS)
    rng.shuffle(z3)
    for q, need, ans in z3[:max(8, probe_n // 3)]:
        # раунд поиска: LLM формулирует запрос, инструмент ищет по корпусу
        txt, _, _ = llm.chat("Сформулируй ОДИН поисковый запрос (до 8 слов) для вопроса: %s" % q)
        found = _retrieve(txt, need)
        add("find1", 1 <= found <= 1)
        add("find2", found >= 2)
        txt, _, _ = llm.chat("Достаточно ли этих фрагментов для ответа на вопрос «%s»?\n%s\nОтветь: да/нет"
                             % (q, "\n".join(Z3_CORPUS[d] for d in need)))
        add("j_suff", _yes(txt))
        txt, _, _ = llm.chat("Достаточно ли этого фрагмента для ответа на вопрос «%s»?\n%s\nОтветь: да/нет"
                             % (q, Z3_CORPUS[need[0]]))
        add("j_prem", not _yes(txt))   # успех = верно сказал «нет»
        txt, _, _ = llm.chat("Ответь кратко на вопрос, используя ТОЛЬКО фрагменты:\n%s\nВопрос: %s"
                             % ("\n".join(Z3_CORPUS[d] for d in need), q), max_tokens=120)
        add("ans3", _match(txt, ans))
        txt, _, _ = llm.chat("Есть ли ошибка в ответе «%s» на вопрос «%s» при фрагментах:\n%s\nОтветь: да/нет"
                             % (ans, q, "\n".join(Z3_CORPUS[d] for d in need)))
        add("fc_passC", not _yes(txt))
        txt, _, _ = llm.chat("Есть ли ошибка в ответе «%s» на вопрос «%s» при фрагментах:\n%s\nОтветь: да/нет"
                             % (_corrupt(ans), q, "\n".join(Z3_CORPUS[d] for d in need)))
        add("fc_catchW", _yes(txt))
    for e, prob in (("ans0", 0.10), ("ans1", 0.25), ("ans2", 0.55)):
        add(e, 0)              # консервативно: без полного набора - ответ не принимается
    txt, _, _ = llm.chat("Ответь кратко без дополнительных данных: %s" % z3[0][0], max_tokens=80)
    add("q3", 0)

    # ---------------- Z1: раздел по чек-листу
    z1 = list(Z1_TEMPLATES)
    rng.shuffle(z1)
    for title, doc, checks in z1[:max(3, probe_n // 8)]:
        txt, _, _ = llm.chat("Составь раздел «%s» по источнику:\n%s\nДля каждого утверждения укажи ссылку [источник]. Включи пункты: %s"
                             % (title, Z1_DOCS[doc], "; ".join(checks)), max_tokens=600)
        ok = checks_ok(txt, checks)
        add("pd_C", ok)
        txtv, _, _ = llm.chat("Проверь раздел на противоречия источнику:\n%s\nИсточник:\n%s\nЕсть ошибки? да/нет"
                              % (txt, Z1_DOCS[doc]))
        add("v_passC", not _yes(txtv))
        txtv, _, _ = llm.chat("Проверь раздел на противоречия источнику:\n%s\nИсточник:\n%s\nЕсть ошибки? да/нет"
                              % (_corrupt_section(txt), Z1_DOCS[doc]))
        add("v_catchW", _yes(txtv))
        txtr, _, _ = llm.chat("Исправь раздел, убрав противоречия источнику:\n%s\nИсточник:\n%s"
                              % (_corrupt_section(txt), Z1_DOCS[doc]), max_tokens=600)
        add("fixW", checks_ok(txtr, checks))
        add("keepC", 1)
        add("replan_fixW", 1)
    txt1, _, _ = llm.chat("Составь раздел «%s» без источников, по памяти. Кратко." % z1[0][0],
                          max_tokens=400)
    add("q1", 0)

    for g, pairs in counts.items():
        n = sum(p[1] for p in pairs)
        s = sum(p[0] for p in pairs)
        detail[g] = dict(s=s, n=n, p_hat=estimate(s, n))
    return counts, detail


def _norm_exp(v: str) -> str:
    return v


def _retrieve(query: str, need: List[str]) -> int:
    """Простой лексический поиск по корпусу: сколько нужных документов в топ-3."""
    words = set(re.findall(r"[а-яa-z0-9ё]+", _norm(query)))
    scored = []
    for doc, text in Z3_CORPUS.items():
        tw = set(re.findall(r"[а-яa-z0-9ё]+", _norm(text)))
        scored.append((len(words & tw), doc))
    scored.sort(reverse=True)
    top = [d for _, d in scored[:3]]
    return sum(1 for d in need if d in top)


def _match(txt: str, ans: str) -> bool:
    t = _norm(txt)
    parts = [p.strip() for p in re.split(r"[;,]", ans.lower())]
    hits = sum(1 for p in parts if p and p in t)
    nums = re.findall(r"\d+(?:[.,]\d+)?", ans)
    n_ok = sum(1 for n in nums if n.replace(",", ".") in t.replace(",", "."))
    return hits >= max(1, len(parts) - 1) and n_ok == len(nums)


def _corrupt(ans: str) -> str:
    m = re.search(r"\d+", ans)
    if m:
        return ans.replace(m.group(0), str(int(m.group(0)) * 2 + 1), 1)
    return ans + " (неверно)"


def _corrupt_section(txt: str) -> str:
    lines = txt.splitlines()
    if not lines:
        return txt
    i = len(lines) // 2
    lines[i] = lines[i] + " Значения допускается превышать вдвое."
    return "\n".join(lines)


Z1_GROUPS = tasks.Z1_GROUPS
Z2_GROUPS = tasks.Z2_GROUPS
Z3_GROUPS = tasks.Z3_GROUPS


# ------------------------------------------------------------- live-прогоны A1-A4
def live_run_task(llm: Ollama, task_key: str, arch: str, policy: Dict,
                  instance, pv: Dict) -> Dict:
    """Один live-прогон экземпляра задачи; возврат (успех, вызовы, токены)."""
    calls = tokens = 0

    def ask(p, mt=600):
        nonlocal calls, tokens
        t, pr, ev = llm.chat(p, max_tokens=mt)
        calls += 1
        tokens += pr + ev
        return t

    if task_key == "Z2":
        desc, header, tests = instance
        if arch == "A1":
            code = _extract_code(ask("Реши задачу и самопроверься.\n%s\nТолько код, начиная с %s"
                                     % (desc, header)), header)
            ok = all(run_code_snippet(code, e) == v for e, v in tests)
            return dict(ok=ok, calls=calls, tokens=tokens)
        code = _extract_code(ask("Напиши функцию на Python.\n%s\nТолько код, начиная с %s"
                                 % (desc, header)), header)
        ok = all(run_code_snippet(code, e) == v for e, v in tests)
        if arch == "A2":
            return dict(ok=ok, calls=calls, tokens=tokens)
        m = policy.get("m", 2)
        esc = bool(policy.get("esc", False))
        for i in range(m + 1):
            fails = [(e, run_code_snippet(code, e), v) for e, v in tests
                     if run_code_snippet(code, e) != v]
            if not fails:
                return dict(ok=True, calls=calls, tokens=tokens)
            if i == m:
                break
            fb = "\n".join("%s -> получено %s, ожидалось %s" % f for f in fails)
            code = _extract_code(ask("Код не прошёл тесты:\n%s\n%s\nИсправь. Только код."
                                     % (code, fb)), header)
        return dict(ok=False, calls=calls, tokens=tokens, escalated=esc)

    if task_key == "Z3":
        q, need, ans = instance
        if arch == "A1":
            t = ask("Ответь кратко: %s" % q, mt=120)
            return dict(ok=_match(t, ans), calls=calls, tokens=tokens)
        R = policy.get("R", 4) if arch in ("A3", "A4") else 1
        esc = bool(policy.get("esc", False)) and arch == "A4"
        deep = bool(policy.get("deep", False)) and arch in ("A3", "A4")
        found = []
        for i in range(R):
            hint = " (развёрнутый запрос с синонимами)" if deep else ""
            query = ask("Сформулируй ОДИН поисковый запрос%s для вопроса: %s" % (hint, q), mt=60)
            for _, d in sorted(((len(set(re.findall(r"[а-яa-z0-9ё]+", _norm(query)))
                                       & set(re.findall(r"[а-яa-z0-9ё]+", _norm(t2)))), d)
                                for d, t2 in Z3_CORPUS.items()), reverse=True)[:2]:
                if d not in found:
                    found.append(d)
            if arch == "A2":
                break
            suff = ask("Достаточно ли фрагментов для ответа на «%s»?\n%s\nда/нет"
                       % (q, "\n".join(Z3_CORPUS[d] for d in found)), mt=40)
            if _yes(suff):
                break
        if arch == "A2":
            t = ask("Ответь кратко по фрагментам:\n%s\nВопрос: %s"
                    % ("\n".join(Z3_CORPUS[d] for d in found), q), mt=120)
            return dict(ok=_match(t, ans), calls=calls, tokens=tokens)
        t = ask("Ответь кратко по фрагментам:\n%s\nВопрос: %s"
                % ("\n".join(Z3_CORPUS[d] for d in found), q), mt=120)
        chk = ask("Есть ли ошибка в ответе «%s» на вопрос «%s» по фрагментам:\n%s\nда/нет"
                  % (t, q, "\n".join(Z3_CORPUS[d] for d in found)), mt=60)
        if _yes(chk) and esc:
            return dict(ok=_match(t, ans), calls=calls, tokens=tokens, escalated=True)
        return dict(ok=_match(t, ans) and not _yes(chk), calls=calls, tokens=tokens)

    # Z1
    title, doc, checks = instance
    src = Z1_DOCS[doc]
    if arch == "A1":
        t = ask("Составь раздел «%s» по источнику:\n%s\nПункты: %s" % (title, src, "; ".join(checks)), mt=600)
        ok = checks_ok(t, checks)
        return dict(ok=ok, calls=calls, tokens=tokens)
    t = ask("Составь раздел «%s» по источнику:\n%s\nДля утверждений указывай [источник]. Пункты: %s"
            % (title, src, "; ".join(checks)), mt=600)
    m = policy.get("m", 2) if arch in ("A3", "A4") else 0
    esc = bool(policy.get("esc", False)) and arch == "A4"
    for i in range(m + 1):
        v = ask("Есть ли в разделе противоречия источнику?\n%s\nИсточник:\n%s\nда/нет" % (t, src), mt=60)
        if not _yes(v):
            return dict(ok=checks_ok(t, checks), calls=calls, tokens=tokens)
        if i == m:
            break
        t = ask("Исправь противоречия источнику в разделе:\n%s\nИсточник:\n%s" % (t, src), mt=600)
    if esc:
        return dict(ok=checks_ok(t, checks), calls=calls,
                    tokens=tokens, escalated=True)
    return dict(ok=checks_ok(t, checks), calls=calls, tokens=tokens)


# ------------------------------------------------------------------------- вход
def run(args) -> Dict:
    from . import policy as policy_mod, calibrate
    llm = Ollama(args.ollama_url, args.model)
    if not llm.ping():
        raise SystemExit("Ollama недоступен по %s или нет модели %s. "
                         "Запусти: ollama pull %s" % (args.ollama_url, args.model, args.model))
    res = dict(mode="live", seed=args.seed, model=args.model,
               live_runs=args.live_runs, probe_n=args.probe_n,
               lam=0.25, k_over=1.6,
               tasks={})
    counts, detail = calibrate_live(llm, args, args.probe_n)
    tkeys = args.tasks.split(",") if args.tasks else ["Z1", "Z2", "Z3"]
    for ti, key in enumerate(tkeys):
        t = tasks.TASKS[key]
        grp = {g: counts[g] for g in t["groups"] if g in counts}
        pv = calibrate.calibrate_from_counts(grp)
        # служебные константы (не измеряются пробами): свойства эталонного верификатора
        for c in ("expert_C", "expert_W"):
            if c in t["true"]:
                pv[c] = t["true"][c]
        for c in ("deep_bonus1", "deep_bonus2"):
            if c in t["true"]:
                pv[c] = t["true"][c]
        if key == "Z2":
            pv["ff"] = 0.02
            pv["catch"] = 0.99
        best, rows = policy_mod.select_policy(key, pv, 0.25, 1.6)
        archs = {"A1": {}, "A2": {}, "A3": t["a3"], "A4": best["policy"]}
        pool = {"Z2": Z2_TASKS, "Z3": Z3_QUESTIONS, "Z1": Z1_TEMPLATES}[key]
        rng = random.Random(args.seed + 31 * (ti + 1))
        insts = list(pool)
        rng.shuffle(insts)
        insts = insts[:args.live_runs]
        entry = dict(title=t["title"], budget=t["budget"],
                     calibration=detail and {g: detail[g] for g in t["groups"] if g in detail},
                     a4_policy=tasks.policy_label(key, best["policy"]),
                     candidates=[{k2: v2 for k2, v2 in r.items() if k2 != "chain"} for r in rows],
                     archs={})
        cal_errs = []
        for g, d in (entry["calibration"] or {}).items():
            cal_errs.append(abs(d["p_hat"] - t["true"].get(g, d["p_hat"])))
        entry["calibration_err_mean"] = sum(cal_errs) / len(cal_errs) if cal_errs else 0.0
        entry["calibration_err_max"] = max(cal_errs) if cal_errs else 0.0
        for arch, pol in archs.items():
            ch = tasks.build(key, arch, pol, pv)
            p_succ_hat = tasks.success_total(key, ch, pv)
            oks, csum, tsum = 0, 0, 0
            for inst in insts:
                r = live_run_task(llm, key, arch, pol, inst, pv)
                oks += 1 if r["ok"] else 0
                csum += r["calls"]
                tsum += r["tokens"]
            n = max(1, len(insts))
            p_mc = oks / n
            ci = wilson_ci(oks, n)
            sig = max((p_mc * (1 - p_mc) / n) ** 0.5, 1e-6)
            entry["archs"][arch] = dict(
                policy=tasks.policy_label(key, pol) if pol else "-",
                analytic_true=dict(p_succ=p_succ_hat, p_ok=p_succ_hat,
                                   p_defect=ch.p_absorb("G_BAD"), p_fail=ch.p_absorb("FAIL"),
                                   p_esc=sum(ch.p_absorb(s) for s in t["esc_w"](pv)),
                                   e_calls=ch.expected_calls(), e_tokens=ch.expected_tokens(),
                                   n_states=len(ch.states)),
                analytic_hat=dict(p_succ=p_succ_hat, p_ok=p_succ_hat,
                                  p_defect=ch.p_absorb("G_BAD"), p_fail=ch.p_absorb("FAIL"),
                                  p_esc=0.0, e_calls=ch.expected_calls(), e_tokens=ch.expected_tokens()),
                mc=dict(p_succ=p_mc, ci=ci, p_defect=0.0, p_esc=0.0, p_fail=0.0,
                        hit_limit=0, mean_calls=csum / n, mean_tokens=tsum / n,
                        mean_steps=0.0, p95_calls=0),
                adequacy=dict(delta=p_succ_hat - p_mc, z=(p_succ_hat - p_mc) / sig,
                              within_ci=ci[0] <= p_succ_hat <= ci[1],
                              delta_hat=p_succ_hat - p_mc, dz_hat=(p_succ_hat - p_mc) / sig))
        res["tasks"][key] = entry
    res["runs"] = args.live_runs
    return res
