"""Агрегирование механизма выигрыша по сырым live-трассам.

Чистые функции: принимают списки записей трасс (как в jsonl) и списки задач,
возвращают JSON-совместимые словари. Никаких обращений к Ollama или runner.py.
"""


def _primary_event(trace):
    """Первичная генерация: A1 -> q1; ревизионные А2–А4 (Т1/Т2) -> первый p0;
    Т3 (Z3) -> первый ответ после поиска: ans5 (полный набор свидетельств),
    иначе ans_incomplete. Отдельной генерации до поиска в контуре Т3 нет,
    поэтому p0 для Т3 не выдумывается."""
    events = trace.get("events", [])
    # Семантику первичного события определяет фактически исполненная архитектура,
    # а не метка сравнения: А4 может обозначать выбранный одиночный вызов.
    arch = trace.get("arch")
    if arch == "A1":
        groups = ("q1",)
    elif trace.get("task_key") == "Z3":
        groups = ("ans5", "ans_incomplete")
    else:
        groups = ("p0",)
    for event in events:
        if event.get("group") in groups:
            return event
    return None


def _first_event(trace, group):
    for event in trace.get("events", []):
        if event.get("group") == group:
            return event
    return None


def _evidence_completeness(trace, task):
    """Доля найденных обязательных свидетельств для Т3 по полю found."""
    found = trace.get("found")
    need = (task or {}).get("need")
    if found is None or not need:
        return None
    return len(set(found) & set(need)) / len(need)


def _artifact_share(trace):
    """Доля объективно правильных промежуточных артефактов (ревизионные Т1/Т2)."""
    artifacts = trace.get("artifacts", [])
    if not artifacts:
        return None
    return sum(bool(a.get("correct")) for a in artifacts) / len(artifacts)


def aggregate_mechanism(traces, tasks, task_key):
    """Механизм выигрыша по одному task_key, разбитый по архитектурам.

    traces: записи трасс одного task_key (все фазы/архитектуры).
    tasks: задачи этого task_key (для need и артефактов).
    """
    task_by_id = {task["id"]: task for task in tasks}
    rows = {}
    for trace in traces:
        if trace.get("task_key") != task_key:
            continue
        arch = trace.get("reported_arch", trace.get("arch"))
        if arch == "probe":
            continue
        row = rows.setdefault(arch, dict(
            task_key=task_key, arch=arch, actual_arch=trace.get("arch"), n_runs=0,
            primary_correct=0, primary_wrong=0, primary_unknown=0,
            caught_primary_errors=0, fixed_errors=0, kept_correct=0,
            accepted_correct=0, accepted_wrong=0,
            rejected_correct=0, rejected_wrong=0,
            final_correct=0, tech_errors=0,
            evidence_completeness_sum=0.0, evidence_completeness_n=0,
            intermediate_correct_share_sum=0.0, intermediate_correct_share_n=0))
        row["n_runs"] += 1
        primary = _primary_event(trace)
        if primary is None:
            row["primary_unknown"] += 1
        elif primary.get("outcome"):
            row["primary_correct"] += 1
        else:
            row["primary_wrong"] += 1
        catch_group = "fc_catch_w" if task_key == "Z3" else "catch_w"
        catch = _first_event(trace, catch_group)
        if catch is not None and catch.get("outcome") == 1:
            row["caught_primary_errors"] += 1
        fix = _first_event(trace, "fix_w")
        if fix is not None and fix.get("outcome") == 1:
            row["fixed_errors"] += 1
        elif task_key == "Z3" and primary is not None and not primary.get("outcome") and trace.get("correct"):
            row["fixed_errors"] += 1
        keep = _first_event(trace, "keep_c")
        if keep is not None and keep.get("outcome") == 1:
            row["kept_correct"] += 1
        accept_group = "fc_accept_c" if task_key == "Z3" else "accept_c"
        for event in trace.get("events", []):
            group, outcome = event.get("group"), event.get("outcome")
            if group in (accept_group, catch_group):
                if group == accept_group:
                    row["accepted_correct" if outcome else "rejected_correct"] += 1
                else:
                    # outcome=1: ошибка поймана (верификатор отклонил неверное);
                    # outcome=0: неверное принято (ложное принятие неправильного).
                    if outcome:
                        row["rejected_wrong"] += 1
                    else:
                        row["accepted_wrong"] += 1
        row["final_correct"] += int(bool(trace.get("correct")))
        row["tech_errors"] += int(bool(trace.get("error")))
        task = task_by_id.get(trace.get("task_id"))
        if task_key == "Z3":
            completeness = _evidence_completeness(trace, task)
            if completeness is not None:
                row["evidence_completeness_sum"] += completeness
                row["evidence_completeness_n"] += 1
        else:
            share = _artifact_share(trace)
            if share is not None:
                row["intermediate_correct_share_sum"] += share
                row["intermediate_correct_share_n"] += 1
    result = {}
    for arch in sorted(rows):
        row = rows[arch]
        n = row["n_runs"]
        actual_arch = row.get("actual_arch") or arch
        result[arch] = dict(
            task_key=task_key, arch=arch, actual_arch=actual_arch, n_runs=n,
            primary=dict(correct=row["primary_correct"], wrong=row["primary_wrong"],
                         unknown=row["primary_unknown"],
                         note=("q1" if actual_arch == "A1" else
                               ("ans5 (полный набор из 5 свидетельств) либо ans_incomplete — "
                                "первый ответ формируется после поискового контура; отдельной "
                                "первичной генерации до поиска в контуре Т3 нет"
                                if task_key == "Z3" else "p0"))),
            caught_primary_errors=row["caught_primary_errors"],
            fixed_errors=row["fixed_errors"],
            kept_correct=row["kept_correct"],
            verification=dict(accepted_correct=row["accepted_correct"],
                              accepted_wrong=row["accepted_wrong"],
                              rejected_correct=row["rejected_correct"],
                              rejected_wrong=row["rejected_wrong"]),
            final_correct=row["final_correct"],
            final_correct_rate=(row["final_correct"] / n) if n else None,
            tech_errors=row["tech_errors"],
            evidence_completeness_mean=(
                row["evidence_completeness_sum"] / row["evidence_completeness_n"]
                if row["evidence_completeness_n"] else None)
            if task_key == "Z3" else None,
            intermediate_correct_share_mean=(
                row["intermediate_correct_share_sum"] / row["intermediate_correct_share_n"]
                if row["intermediate_correct_share_n"] else None)
            if task_key != "Z3" else None,
        )
    return result


def paired_first_error_outcomes(a4_traces, a1_traces):
    """Связать выигрыш А4 с задачами, где одиночный агент (А1) ошибся.

    Сопоставление строго по (task_key, task_id); используются только прогоны
    фазы test обеих архитектур, чтобы не смешивать фазы. Атрибуция честная:
    считаются только задачи, где А1 реально ошибся на первичной генерации
    (q1 outcome=0), а для А4 на той же задаче берётся итог.
    """
    def _key(trace):
        return (trace.get("task_key"), trace.get("task_id"))

    def _test_rows(traces, arch):
        out = {}
        for trace in traces:
            if trace.get("phase") != "test":
                continue
            if trace.get("reported_arch", trace.get("arch")) != arch:
                continue
            out[_key(trace)] = trace
        return out

    a1 = _test_rows(a1_traces, "A1")
    a4 = _test_rows(a4_traces, "A4")
    paired = []
    for key, a1_trace in sorted(a1.items(), key=lambda item: (item[0][0] or "", item[0][1] or "")):
        primary = _primary_event(a1_trace)
        if primary is None or primary.get("outcome"):
            continue  # А1 не ошибся на первичной генерации — задача не подходит
        a4_trace = a4.get(key)
        paired.append(dict(task_key=key[0], task_id=key[1],
                           a1_primary_correct=False,
                           a4_present=a4_trace is not None,
                           a4_final_correct=(bool(a4_trace.get("correct"))
                                             if a4_trace is not None else None),
                           a4_outcome=(a4_trace.get("outcome")
                                       if a4_trace is not None else None),
                           a4_fixed=(int(bool(a4_trace.get("correct")))
                                     if a4_trace is not None and a4_trace.get("task_key") == "Z3"
                                     else (_first_event(a4_trace, "fix_w") or {}).get("outcome")
                                     if a4_trace is not None else None)))
    n = len(paired)
    with_a4 = [row for row in paired if row["a4_present"]]
    return dict(
        n_paired=n,
        n_with_a4=len(with_a4),
        a4_final_correct=sum(row["a4_final_correct"] for row in with_a4),
        a4_final_correct_rate=(
            sum(row["a4_final_correct"] for row in with_a4) / len(with_a4))
        if with_a4 else None,
        a4_fixed_primary=sum(row["a4_fixed"] == 1 for row in with_a4),
        a4_outcome_counts={
            name: sum(row["a4_outcome"] == name for row in with_a4)
            for name in ("G_OK", "G_BAD", "FAIL", "ESC")},
        note=("только задачи, где А1 ошибся на первичной генерации (q1 по полному корпусу); "
              "итог А4 на тех же задачах. Для Т3 ответ А4 формируется после поискового "
              "контура, поэтому сравнение отражает весь контур, а не одну генерацию"),
        tasks=paired)
