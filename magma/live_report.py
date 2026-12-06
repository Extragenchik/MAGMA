"""Человекочитаемый отчёт по живому эксперименту без неподтверждённых выводов."""
import os


def num(value, digits=3):
    if value is None:
        return "н/д"
    return ("%.*f" % (digits, value)).replace(".", ",")


def ci(values, digits=3):
    return "н/д" if values is None else "[%s; %s]" % (num(values[0], digits), num(values[1], digits))


ARCH_RU = {"A1": "А1", "A2": "А2", "A3": "А3", "A4": "А4"}
GROUP_RU = {
    "p0": "первичная генерация",
    "q1": "единственный вызов",
    "accept_c": "подтверждение верного артефакта",
    "keep_c": "сохранение верного исправления",
    "catch_w": "отклонение ошибочного артефакта",
    "fix_w": "исправление ошибочного артефакта",
    "find0": "поиск: новых свидетельств нет",
    "find1": "поиск: одно новое свидетельство",
    "find2": "поиск: два новых свидетельства",
    "find3": "поиск: три новых свидетельства",
    "find4": "поиск: четыре новых свидетельства",
    "find5": "поиск: пять новых свидетельств",
    "j_suff": "заключение о достаточности полного набора",
    "j_prem": "заключение о достаточности неполного набора",
    "ans5": "ответ при полном наборе",
    "fc_accept_c": "подтверждение верного ответа",
    "fc_catch_w": "отклонение ошибочного ответа",
}


def comparison_label(name):
    left, right = name.split("_vs_")
    return "%s − %s" % (ARCH_RU.get(left, left), ARCH_RU.get(right, right))


def comparison_verdict(comparison):
    if comparison is None:
        return "интервал не рассчитан"
    low, high = comparison["ci"]
    if comparison["delta"] == 0 and low == high == 0:
        return "по измерениям различий нет"
    if low > 0:
        return "положительная разность не пересекает ноль"
    if high < 0:
        return "отрицательная разность не пересекает ноль"
    return "интервал включает ноль, различие не разрешено выборкой"


def build_live_report(res, outdir):
    lines = []
    add = lines.append
    add("# Результаты эксперимента: методология МАГМА")
    add("")
    add("Модель: **%s**. Режим: **%s**. Зерно: %d." % (res["model"], res["mode"], res["seed"]))
    if res["mode"] == "diagnostic":
        add("")
        add("| Рассуждение | Лимит | Завершение | Токенов ответа | Содержимое | Начало рассуждения |")
        add("|---|---|---|---|---|---|")
        for row in res["diagnostic"]:
            add("| %s | %d | %s | %d | %s | %s |" % (
                row["think"], row["limit"], row["done_reason"], row["completion_tokens"],
                repr(row["content"]), repr(row["thinking"][:100])))
        text = "\n".join(lines) + "\n"
    else:
        add("Идентификатор модели: `%s`. Режим рассуждения: %s, температура: %s." % (
            res["model_info"].get("digest", "?"),
            "включён" if res.get("think") else "отключён", num(res["temperature"], 1)))
        add("Тип прогона: **%s**. Коэффициент стоимости: %s. Эскалация в успех не включена." % (
            "пилотный" if res["split"] == "pilot" else "основной", num(res["lam"], 2)))
        add("Контекстное окно Ollama (num_ctx): %d. Схема результатов: `%s`. "
            "Дайджест набора данных: `%s`." % (
                res.get("num_ctx", 0), res.get("schema", "?"),
                str(res.get("dataset_digest", ""))[:12]))
        add("")
        if res["model_info"].get("digest") == "stub":
            add("> Исполнение проверено управляемой заглушкой; эти числа не являются "
                "измерением БЯМ и в статью не входят. Калибровочные и итоговые задания "
                "не пересекаются; прогноз строится только по калибровке.")
        else:
            add("> Измерены ответы реальной БЯМ. Калибровочные и итоговые задания не пересекаются. "
                "Прогноз строится только по калибровке; доверительный интервал прогноза учитывает "
                "апостериорную неопределённость переходов. Все исходные ответы сохранены в traces/.")
        for task_key, entry in res["tasks"].items():
            add("")
            add("## Т%s. %s" % (task_key[1], entry["title"]))
            add("")
            add("Калибровочных заданий: %d; итоговых заданий на архитектуру: %d. Выбранная политика А4: **%s**." % (
                len(entry["calibration_ids"]), len(entry["test_ids"]), entry["a4_policy"]))
            add("")
            add("### Калибровка переходов")
            add("")
            add("| Группа | Успехов | Наблюдений | Оценка | 95% ДИ |")
            add("|---|---|---|---|---|")
            for group, row in entry["calibration"].items():
                add("| %s | %d | %d | %s | %s |" % (
                    GROUP_RU.get(group, group), row["s"], row["n"], num(row["p_hat"]), ci(row["ci"])))
            add("")
            add("### Сравнение архитектур на отложенных заданиях")
            add("")
            add("| Архитектура | n | Прогноз успеха [95% интервал] | Успех [95% ДИ] | Ошибка прогноза | Скрытый дефект | Отказ | Эскалация | Вызовы | Токены |")
            add("|---|---|---|---|---|---|---|---|---|---|")
            for arch in ("A1", "A2", "A3", "A4"):
                row = entry["archs"][arch]
                analytic, empirical = row["analytic_hat"], row["mc"]
                add("| %s | %d | %s %s | %s %s | %+s | %s | %s | %s | %s | %s |" % (
                    ARCH_RU[arch], empirical["n"], num(analytic["p_succ"]), ci(analytic["p_succ_ci"]),
                    num(empirical["p_succ"]), ci(empirical["ci"]),
                    num(row["adequacy"]["delta"]), num(empirical["p_defect"]),
                    num(empirical["p_fail"]), num(empirical["p_esc"]),
                    num(empirical["mean_calls"], 2), num(empirical["mean_tokens"], 0)))
            add("")
            add("### Парные различия А4 на одних и тех же заданиях")
            add("")
            add("| Сравнение | Разность вероятностей успеха | 95% бутстрэп-интервал | Пар | Семейств | Интерпретация |")
            add("|---|---|---|---|---|---|")
            for name, row in entry["comparisons"].items():
                if row:
                    add("| %s | %+s | %s | %d | %d | %s |" % (
                        comparison_label(name), num(row["delta"]), ci(row["ci"]),
                        row["pairs"], row["clusters"], comparison_verdict(row)))
            add("")
            add("Средняя измеренная стоимость операции (входные + выходные токены): " +
                ", ".join("%s = %s" % (name, num(value, 0)) for name, value in sorted(entry["costs"].items())) + ".")
            mech = entry.get("mechanism")
            if mech:
                add("")
                add("### Механизм: первичные ошибки, перехват и исправление (тестовые прогоны)")
                add("")
                if task_key == "Z3":
                    add("> Для Т3 первичный ответ архитектур А2–А4 формируется **после** поискового "
                        "контура: при полном наборе из 5 обязательных свидетельств это событие "
                        "ответа при полном наборе, иначе - ответ при неполном наборе. Отдельной "
                        "генерации до поиска в этих контурах нет, поэтому «первичная ошибка» - это "
                        "ошибка ответа, построенного на уже найденных фрагментах. А1 получает все "
                        "8 фрагментов корпуса целиком, А2-А4 - только фрагменты, найденные поиском; "
                        "«полнота свидетельств» - доля найденных из 5 обязательных свидетельств.")
                else:
                    add("> Первичная генерация: единственный вызов для А1, первичная генерация "
                        "для А2-А4. «Поймано» - верификатор отклонил неверный артефакт; "
                        "«исправлено» - следующая ревизия стала объективно верной. «Доля верных "
                        "промежуточных артефактов» - доля объективно правильных промежуточных "
                        "артефактов прогона.")
                add("")
                add("| Архитектура | Прогонов | Первичных ошибок | Поймано верификатором | Исправлено | Верных итогов | %s |" % (
                    "Полнота свидетельств" if task_key == "Z3" else "Доля верных пром. артефактов"))
                add("|---|---|---|---|---|---|---|")
                for arch in ("A1", "A2", "A3", "A4"):
                    row = mech.get(arch)
                    if not row:
                        continue
                    extra = (row.get("evidence_completeness_mean") if task_key == "Z3"
                             else row.get("intermediate_correct_share_mean"))
                    add("| %s | %d | %d | %d | %d | %d | %s |" % (
                        ARCH_RU[arch], row["n_runs"], row["primary"]["wrong"], row["caught_primary_errors"],
                        row["fixed_errors"], row["final_correct"], num(extra)))
            paired = entry.get("paired_first_error")
            if paired:
                add("")
                add("### Парные исходы на задачах с первичной ошибкой А1")
                add("")
                outcome_ru = {"G_OK": "успех", "G_BAD": "скрытый дефект", "FAIL": "отказ", "ESC": "эскалация"}
                fixed_cases = "%d %s" % (paired["a4_fixed_primary"],
                                         "случае" if paired["a4_fixed_primary"] == 1 else "случаях")
                add("Задач, где А1 ошибся на первичной генерации: %d; на тех же задачах есть "
                    "прогон А4: %d. Верный итог А4: %d (доля %s); первичная ошибка исправлена "
                    "контуром А4 в %s; исходы А4: %s." % (
                        paired["n_paired"], paired["n_with_a4"], paired["a4_final_correct"],
                        num(paired["a4_final_correct_rate"]), fixed_cases,
                        ", ".join("%s: %d" % (outcome_ru.get(name, name), count)
                                  for name, count in paired["a4_outcome_counts"].items() if count) or "нет"))
                add("Это описательная атрибуция по подмножеству задач, где А1 ошибся, а не "
                    "доказательство преимущества А4: подмножество выбрано по ошибке А1 и само по "
                    "себе не является случайной выборкой.")
        add("")
        add("## Автоматические выводы")
        add("")
        deltas = []
        for task_key, entry in res["tasks"].items():
            a4 = entry["archs"]["A4"]
            a1 = entry["archs"]["A1"]
            difference = a4["mc"]["p_succ"] - a1["mc"]["p_succ"]
            comparison = entry["comparisons"].get("A4_vs_A1")
            relation = "выше" if difference > 0 else "ниже" if difference < 0 else "равна"
            verdict = comparison_verdict(comparison)
            add("- %s: точечная оценка успеха А4 по сравнению с А1 %s на %+s; парный интервал "
                "разности %s; %s." % (
                    "Т" + task_key[1], relation, num(difference),
                    ci(comparison["ci"]) if comparison else "н/д", verdict))
            for arch in ("A1", "A2", "A3", "A4"):
                deltas.append(abs(entry["archs"][arch]["adequacy"]["delta"]))
        if deltas:
            add("- Абсолютная ошибка точечного прогноза: средняя %s, максимальная %s. "
                "Это проверка на отложенных заданиях, а не сравнение с имитационными параметрами." % (
                    num(sum(deltas) / len(deltas)), num(max(deltas))))
        add("- Отрицательные и статистически неразрешённые различия не заменяются утверждением о преимуществе МАГМА.")
        text = "\n".join(lines) + "\n"
    path = os.path.join(outdir, "results.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return text
