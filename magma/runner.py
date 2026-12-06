"""Клиент Ollama и исполнитель живых архитектур А1–А4."""
import datetime
import json
import os
import random
import re
import time
import urllib.error
import urllib.request

from . import datasets
from .safe_code import extract_code, run_tests

SYS = "Ты - точный инженерный исполнитель. Следуй формату ответа и не выдумывай данные."

Z1_MAX_TOKENS = 1400
Z1_REVISE_TOKENS = 1200
Z3_ANSWER_TOKENS = 700


def append_jsonl(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class Ollama:
    def __init__(self, url, model, think=False, trace_path=None, timeout=600, num_ctx=65536):
        self.url = url.rstrip("/")
        self.model = model
        self.think = think
        self.trace_path = trace_path
        self.timeout = timeout
        self.num_ctx = int(num_ctx)

    def tags(self):
        with urllib.request.urlopen(self.url + "/api/tags", timeout=10) as response:
            return json.load(response).get("models", [])

    def model_info(self):
        for model in self.tags():
            if model.get("name") == self.model:
                return model
        raise RuntimeError("модель %s не найдена в Ollama" % self.model)

    def chat(self, user, system=SYS, max_tokens=700, temperature=0.0, seed=0,
             run_id="diagnostic", operation="unknown", json_format=False):
        body = dict(model=self.model, stream=False, think=self.think,
                    options=dict(temperature=temperature, num_predict=max_tokens, seed=seed,
                                 num_ctx=self.num_ctx),
                    messages=[dict(role="system", content=system), dict(role="user", content=user)])
        if json_format:
            body["format"] = "json"
        started = time.time()
        response = None
        error = None
        for attempt in range(1, 3):
            try:
                request = urllib.request.Request(
                    self.url + "/api/chat", data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=self.timeout) as raw:
                    response = json.load(raw)
                error = None
                break
            except Exception as exc:
                error = type(exc).__name__ + ": " + str(exc)
                if attempt == 1:
                    time.sleep(0.5)
        elapsed = time.time() - started
        message = (response or {}).get("message", {})
        record = dict(
            time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            run_id=run_id, operation=operation, request=body, response=response,
            error=error, transport_attempts=attempt, elapsed_sec=elapsed,
            done_reason=(response or {}).get("done_reason"),
            content=message.get("content", ""), thinking=message.get("thinking", ""),
            prompt_tokens=(response or {}).get("prompt_eval_count", 0) or 0,
            completion_tokens=(response or {}).get("eval_count", 0) or 0)
        record["tokens"] = record["prompt_tokens"] + record["completion_tokens"]
        record["num_ctx"] = self.num_ctx
        record["window_warning"] = None
        if record["prompt_tokens"] + max_tokens > self.num_ctx:
            record["window_warning"] = (
                "prompt_tokens (%d) + num_predict (%d) = %d превышает окно num_ctx=%d; "
                "ответ может быть обрезан или запрос отклонён"
                % (record["prompt_tokens"], max_tokens,
                   record["prompt_tokens"] + max_tokens, self.num_ctx))
        if self.trace_path:
            append_jsonl(self.trace_path, record)
        return record


def decision(text):
    obj = datasets.parse_json_object(text)
    if obj is not None:
        for key in ("ошибки", "недостаточно", "да"):
            if key in obj:
                value = obj[key]
                if isinstance(value, bool):
                    return value
                if str(value).strip().lower() in ("да", "true", "1"):
                    return True
                if str(value).strip().lower() in ("нет", "false", "0"):
                    return False
        for key in ("принять", "достаточно"):
            if key in obj:
                value = obj[key]
                if isinstance(value, bool):
                    return value
                if str(value).strip().lower() in ("да", "true", "1"):
                    return True
                if str(value).strip().lower() in ("нет", "false", "0"):
                    return False
                return None
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    if normalized.startswith("да") or normalized.startswith("yes"):
        return True
    if normalized.startswith("нет") or normalized.startswith("no"):
        return False
    return None


def retrieve(query, task, exclude=None, top_k=3):
    words = set(re.findall(r"[а-яa-z0-9ё]+", query.lower()))
    skip = set(exclude or ())
    scored = []
    for doc_id, text in task["docs"].items():
        if doc_id in skip:
            continue
        doc_words = set(re.findall(r"[а-яa-z0-9ё]+", text.lower()))
        scored.append((len(words & doc_words), doc_id))
    scored.sort(key=lambda row: (-row[0], row[1]))
    return [doc_id for _, doc_id in scored[:top_k]]


def reference_artifact(task_key, task, wrong=False):
    expected = dict(task["expected"])
    if wrong:
        key = next(iter(expected))
        expected[key] = "заведомо неверное значение"
    return json.dumps({"текст": "Технический раздел с контролируемыми сведениями.",
                       "факты": expected, "источники": task.get("need") or [task["source_id"]]},
                      ensure_ascii=False)


class LiveRunner:
    def __init__(self, llm, task_key, budget, seed=1, temperature=0.0):
        self.llm = llm
        self.task_key = task_key
        self.budget = budget
        self.seed = seed
        self.temperature = temperature
        self.correct_artifacts = {}

    def _new_context(self, run_id):
        self.run_id = run_id
        self.calls = self.prompt_tokens = self.completion_tokens = 0
        self.costs = []
        self.events = []
        self.artifacts = []

    def _ask(self, prompt, operation, max_tokens=700, json_format=False):
        self.calls += 1
        response = self.llm.chat(
            prompt, max_tokens=max_tokens, temperature=self.temperature,
            seed=self.seed + self.calls * 97 + len(self.run_id) * 13,
            run_id=self.run_id, operation=operation, json_format=json_format)
        self.prompt_tokens += response["prompt_tokens"]
        self.completion_tokens += response["completion_tokens"]
        self.costs.append(dict(operation=operation, calls=1,
                               prompt_tokens=response["prompt_tokens"],
                               completion_tokens=response["completion_tokens"],
                               tokens=response["tokens"]))
        if response["error"]:
            raise RuntimeError(response["error"])
        if response["done_reason"] == "length":
            raise RuntimeError("ответ модели обрезан по лимиту токенов")
        if not response["content"].strip():
            raise RuntimeError("пустой ответ модели")
        if json_format and datasets.parse_json_object(response["content"]) is None:
            raise RuntimeError("ответ модели не является JSON-объектом")
        if self.prompt_tokens + self.completion_tokens > self.budget:
            raise RuntimeError("исчерпан жёсткий бюджет токенов")
        return response["content"]

    def _event(self, group, outcome, attempt=0, **extra):
        self.events.append(dict(group=group, outcome=int(outcome), attempt=attempt, **extra))

    def _record_cost_zero(self, operation):
        self.costs.append(dict(operation=operation, calls=0, prompt_tokens=0,
                               completion_tokens=0, tokens=0))

    def _base_record(self, task, arch, policy, phase):
        return dict(task_key=self.task_key, task_id=task["id"], arch=arch, policy=policy,
                    phase=phase, run_id=self.run_id, calls=self.calls,
                    prompt_tokens=self.prompt_tokens, completion_tokens=self.completion_tokens,
                    tokens=self.prompt_tokens + self.completion_tokens,
                    events=self.events, costs=self.costs, artifacts=self.artifacts)

    def run(self, task, arch, policy, phase="test", reported_arch=None):
        label = reported_arch or arch
        run_id = "%s/%s/%s/%s" % (phase, self.task_key, task["id"], label)
        self._new_context(run_id)
        try:
            if self.task_key == "Z3":
                outcome, correct, extra = self._run_qa(task, arch, policy)
            else:
                outcome, correct, extra = self._run_revision(task, arch, policy)
            error = None
        except Exception as exc:
            outcome, correct, extra, error = "FAIL", False, {}, type(exc).__name__ + ": " + str(exc)
        record = self._base_record(task, arch, policy, phase)
        record.update(outcome=outcome, correct=bool(correct), reported_arch=label,
                      accepted=outcome in ("G_OK", "G_BAD"), escalated=outcome == "ESC",
                      error=error, **extra)
        return record

    def _revision_artifact(self, task, text):
        if self.task_key == "Z1":
            ok, detail = datasets.structured_ok(text, task)
            return text, ok, detail
        code = extract_code(text, task["header"])
        public_ok, public_actual, public_error = run_tests(code, task["public"])
        hidden_ok, hidden_actual, hidden_error = run_tests(code, task["hidden"])
        all_ok = all(public_ok + hidden_ok)
        detail = dict(public_ok=public_ok, public_actual=public_actual, public_error=public_error,
                      hidden_ok=hidden_ok, hidden_actual=hidden_actual, hidden_error=hidden_error)
        return code, all_ok, detail

    def _revise_prompt(self, task, artifact, correct):
        if self.task_key == "Z1":
            return ("Исправь раздел строго по корпусу документов. Сохрани формат JSON с полями "
                    "«текст», «факты», «источники»; набор полей фактов: %s. Значения возьми из "
                    "действующих документов корпуса по правилам приоритета редакций, для каждого "
                    "факта укажи идентификаторы документов корпуса, которые его подтверждают; "
                    "архивные и неподтверждённые документы не используй.\nКорпус:\n%s\nРаздел:\n%s"
                    % (", ".join(task["fields"]), task["source"], artifact))
        return ("Исправь функцию Python по спецификации и результатам открытых тестов. Если текущий "
                "код не проходит тесты, не возвращай его без изменений: устрани причину несовпадений "
                "и при необходимости замени алгоритм. Верни только код, начиная с %s\n"
                "Спецификация: %s\nТекущий код:\n%s" % (task["header"], task["desc"], artifact))

    def _verify_revision(self, task, artifact, correct, detail):
        # Для контролируемых заданий критерий успеха известен объективно, поэтому
        # верификатором служит та же детерминированная проверка, что и при разметке.
        # Это отделяет эффект архитектуры от случайной надёжности отдельного
        # языкового экземпляра-проверяющего.
        if self.task_key == "Z1":
            self._record_cost_zero("verify")
            return correct, "" if correct else datasets.structured_feedback(artifact, task)
        if self.task_key == "Z2":
            self._record_cost_zero("verify")
            accept = all(detail["public_ok"])
            feedback = []
            for (expr, expected), ok, actual in zip(task["public"], detail["public_ok"], detail["public_actual"]):
                if not ok:
                    feedback.append("%s: получено %s, ожидалось %s" % (expr, actual, expected))
            return accept, "\n".join(feedback)
        raise ValueError("неподдерживаемая задача верификации " + self.task_key)

    def _run_revision(self, task, arch, policy):
        if arch == "A1":
            if self.task_key == "Z1":
                prompt = self._doc_prompt(task, single=True)
                text = self._ask(prompt, "single", max_tokens=Z1_MAX_TOKENS, json_format=True)
            else:
                prompt = ("Реши задачу и самопроверься. Напиши функцию Python без импортов. "
                          "Верни только код, начиная с %s\n%s"
                          % (task["header"], task["desc"]))
                text = self._ask(prompt, "single", max_tokens=600)
            artifact, correct, detail = self._revision_artifact(task, text)
            self._event("q1", correct)
            self.artifacts.append(dict(text=artifact, correct=correct, detail=detail))
            self._remember_artifact(task, artifact, correct)
            return ("G_OK" if correct else "G_BAD"), correct, dict(artifact=artifact)

        if self.task_key == "Z1":
            text = self._ask(self._doc_prompt(task), "generate",
                             max_tokens=Z1_MAX_TOKENS, json_format=True)
        else:
            prompt = ("Напиши функцию Python без импортов. Верни только код, начиная с %s\n%s"
                      % (task["header"], task["desc"]))
            text = self._ask(prompt, "generate", max_tokens=600)
        artifact, correct, detail = self._revision_artifact(task, text)
        self._event("p0", correct, attempt=1)
        self._remember_artifact(task, artifact, correct)
        self.artifacts.append(dict(text=artifact, correct=correct, detail=detail))
        m = 0 if arch == "A2" else int(policy.get("m", 2))
        esc = arch == "A4" and policy.get("esc", False)
        feedback = ""
        for attempt in range(1, m + 2):
            accept, feedback = self._verify_revision(task, artifact, correct, detail)
            self._event("accept_c" if correct else "catch_w",
                        accept if correct else not accept, attempt=attempt)
            if accept:
                return ("G_OK" if correct else "G_BAD"), correct, dict(artifact=artifact)
            if attempt > m:
                return ("ESC" if esc else "FAIL"), correct, dict(artifact=artifact, feedback=feedback)
            previous = correct
            prompt = self._revise_prompt(task, artifact, correct)
            if feedback:
                heading = ("Диагностика верификатора" if self.task_key == "Z1"
                           else "Результаты открытых тестов")
                prompt += "\n%s:\n%s" % (heading, feedback)
                if self.task_key == "Z1":
                    prompt += ("\nОбязательно внеси изменения в раздел по каждой строке диагностики: "
                               "добавь отсутствующие идентификаторы в «источники», удали лишние, "
                               "для каждого неверного поля найди действующее значение в корпусе. "
                               "Не возвращай исходный раздел без изменений.")
            text = self._ask(prompt, "revise",
                             max_tokens=Z1_REVISE_TOKENS if self.task_key == "Z1" else 600,
                             json_format=self.task_key == "Z1")
            artifact, correct, detail = self._revision_artifact(task, text)
            self._event("keep_c" if previous else "fix_w", correct, attempt=attempt)
            self._remember_artifact(task, artifact, correct)
            self.artifacts.append(dict(text=artifact, correct=correct, detail=detail))
        raise AssertionError("недостижимый конец контура исправления")

    def _doc_prompt(self, task, single=False):
        fields = ", ".join('"%s": "значение"' % key for key in task["fields"])
        schema = ("Верни строго JSON: {\"текст\": \"связный раздел\", \"факты\": {"
                  + fields + "}, \"источники\": [\"<идентификатор документа, подтверждающего "
                  "факт 1>\", \"...\"]}. ")
        return ("%sСоставь технический раздел «%s» только по корпусу документов. Самостоятельно "
                "найди действующие, не архивные значения по правилам приоритета редакций из "
                "корпуса. Для каждого факта перечисли идентификаторы документов корпуса, которые "
                "его подтверждают; архивные и неподтверждённые документы не используй. %sКорпус:\n%s"
                % ("Самопроверь ответ. " if single else "", task["title"],
                   schema, task["source"]))

    def _remember_artifact(self, task, artifact, correct):
        if correct:
            self.correct_artifacts[task["id"]] = artifact

    def _qa_answer_prompt(self, task, doc_ids, single=False):
        fragments = "\n".join(task["docs"][doc] for doc in doc_ids)
        facts = ", ".join('"%s": "..."' % field for field in task["fields"])
        schema = ("Верни строго JSON {\"факты\": {" + facts
                  + "}, \"источники\": [\"идентификаторы использованных документов\"]}. "
                  "Нужны все %d фактов и точные идентификаторы подтверждающих документов "
                  "по каждому факту." % len(task["fields"]))
        return ("%sОтветь на вопрос только по фрагментам. %s\nВопрос: %s\nФрагменты:\n%s"
                % ("Самопроверь ответ. " if single else "", schema, task["question"], fragments))

    def _factcheck(self, task, found, answer, correct):
        # Объективный критерий Т3 известен заранее, поэтому факт-контроль
        # детерминирован. Повторные раунды в этом случае ищут недостающие
        # свидетельства, а не компенсируют ошибки слабого языкового проверяющего.
        self._record_cost_zero("factcheck")
        # outcome=1 - проверка выполнила свою функцию: верный ответ принят,
        # ошибочный отклонён. Для детерминированного критерия это всегда так.
        self._event("fc_accept_c" if correct else "fc_catch_w", 1,
                    reason="объективная структурированная проверка")
        return correct

    def _run_qa(self, task, arch, policy):
        n_need = len(task["need"])
        if arch == "A1":
            answer = self._ask(self._qa_answer_prompt(task, list(task["docs"]), True),
                               "single", max_tokens=Z3_ANSWER_TOKENS, json_format=True)
            correct, detail = datasets.structured_ok(answer, task)
            self._event("q1", correct)
            return ("G_OK" if correct else "G_BAD"), correct, dict(artifact=answer, detail=detail)
        rounds = 1 if arch == "A2" else int(policy.get("R", 3))
        esc = arch == "A4" and policy.get("esc", False)
        found = []
        missing = ""
        for attempt in range(1, rounds + 1):
            found_list = "; ".join(
                "%s: %s" % (doc, task["docs"][doc]) for doc in found) or "пока нет"
            query_prompt = (
                "Сформулируй один лексический поисковый запрос до 12 слов для нового раунда "
                "поиска. Запрос должен учитывать: (1) вопрос, (2) уже найденные документы — "
                "не повторяй их слова, (3) каких сведений из вопроса ещё нет среди найденного. "
                "Не выдумывай значения, включай только слова вопроса.\nВопрос: %s\n"
                "Уже найдено: %s\nНе хватает: %s"
                % (task["question"], found_list, missing or "всех сведений пока нет"))
            query = self._ask(query_prompt, "query", max_tokens=100)
            retrieved = retrieve(query, task, exclude=found, top_k=3)
            before = len(set(found) & set(task["need"]))
            for doc in retrieved:
                if doc not in found:
                    found.append(doc)
            after = len(set(found) & set(task["need"]))
            self._event("find", after - before, attempt=attempt, evidence=after)
            if arch != "A2":
                fragments = "\n".join(task["docs"][doc] for doc in found)
                judge_prompt = ("Оцени, достаточно ли фрагментов, чтобы ответить на ВСЕ части "
                                "вопроса (все %d аспектов) и указать подтверждающие документы "
                                "по каждому аспекту. Верни строго JSON "
                                "{\"недостаточно\": true|false, \"чего_не_хватает\": \"...\"}. "
                                "В \"чего_не_хватает\" перечисли аспекты вопроса, которым нет "
                                "подтверждения среди фрагментов (пустая строка, если всё есть).\n"
                                "Вопрос: %s\nФрагменты:\n%s"
                                % (n_need, task["question"], fragments))
                judged = self._ask(judge_prompt, "judge", max_tokens=120, json_format=True)
                insufficient = decision(judged)
                sufficient = False if insufficient is None else not insufficient
                judge_obj = datasets.parse_json_object(judged) or {}
                missing = str(judge_obj.get("чего_не_хватает", "")).strip()
                self._event("j_suff" if after == n_need else "j_prem", sufficient,
                            attempt=attempt, evidence=after)
                if not sufficient and attempt < rounds:
                    continue
            answer = self._ask(self._qa_answer_prompt(task, found), "answer",
                               max_tokens=Z3_ANSWER_TOKENS, json_format=True)
            correct, detail = datasets.structured_ok(answer, task)
            if after == n_need:
                self._event("ans5", correct, attempt=attempt)
            else:
                self._event("ans_incomplete", correct, attempt=attempt, evidence=after)
            accept = self._factcheck(task, found, answer, correct)
            if accept:
                return ("G_OK" if correct else "G_BAD"), correct, dict(artifact=answer, found=found, detail=detail)
            if attempt == rounds:
                return ("ESC" if esc else "FAIL"), correct, dict(artifact=answer, found=found, detail=detail)
        raise AssertionError("недостижимый конец поискового контура")

    def probe(self, task, group, phase="calibration", sequence=0):
        """Адресная проба редкого перехода на модельном или эталонном артефакте."""
        run_id = "%s/%s/%s/probe-%s-%d" % (phase, self.task_key, task["id"], group, sequence)
        self._new_context(run_id)
        try:
            if self.task_key == "Z3":
                self._probe_qa(task, group)
            else:
                self._probe_revision(task, group)
            error = None
        except Exception as exc:
            error = type(exc).__name__ + ": " + str(exc)
        record = self._base_record(task, "probe", {"group": group}, phase)
        record.update(outcome="PROBE", correct=False, accepted=False, escalated=False, error=error)
        return record

    def _probe_revision(self, task, group):
        correct = group in ("accept_c", "keep_c")
        if self.task_key == "Z1":
            artifact = reference_artifact(self.task_key, task, wrong=not correct)
            artifact, actual_correct, detail = self._revision_artifact(task, artifact)
        else:
            artifact = (self.correct_artifacts.get(task["id"]) if correct else task["header"] + "\n    return None\n")
            if artifact is None:
                raise RuntimeError("нет корректного артефакта для адресной пробы")
            artifact, actual_correct, detail = self._revision_artifact(task, artifact)
        if group in ("accept_c", "catch_w"):
            accept, _ = self._verify_revision(task, artifact, actual_correct, detail)
            self._event("accept_c" if actual_correct else "catch_w", accept if actual_correct else not accept)
        else:
            prompt = self._revise_prompt(task, artifact, actual_correct)
            revised = self._ask(prompt, "revise",
                                max_tokens=Z1_REVISE_TOKENS if self.task_key == "Z1" else 600,
                                json_format=self.task_key == "Z1")
            _, now_correct, _ = self._revision_artifact(task, revised)
            self._event("keep_c" if actual_correct else "fix_w", now_correct)

    def _probe_qa(self, task, group):
        if group in ("ans5", "ans3"):
            answer = self._ask(self._qa_answer_prompt(task, task["need"]), "answer",
                               max_tokens=Z3_ANSWER_TOKENS, json_format=True)
            correct, _ = datasets.structured_ok(answer, task)
            self._event("ans5", correct)
            return
        if group in ("j_suff", "j_prem"):
            found = task["need"] if group == "j_suff" else task["need"][:2]
            fragments = "\n".join(task["docs"][doc] for doc in found)
            prompt = ("Достаточно ли фрагментов для всех частей вопроса? Верни "
                      "{\"недостаточно\": true} или {\"недостаточно\": false}.\nВопрос: %s\n%s"
                      % (task["question"], fragments))
            answer = self._ask(prompt, "judge", max_tokens=80, json_format=True)
            insufficient = decision(answer)
            sufficient = False if insufficient is None else not insufficient
            self._event(group, sufficient, evidence=len(found))
            return
        correct = group == "fc_accept_c"
        artifact = reference_artifact(self.task_key, task, wrong=not correct)
        actual, _ = datasets.structured_ok(artifact, task)
        self._factcheck(task, task["need"], artifact, actual)
