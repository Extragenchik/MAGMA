"""Небольшие статистические процедуры живого эксперимента."""
import random


def cluster_id(task):
    return task.get("family") or task.get("system") or task.get("source_id") or "all"


def paired_bootstrap(left, right, task_by_id, samples=5000, seed=1):
    """Парная разность долей правильных исходов с бутстрэпом по семействам."""
    right_by_id = {row["task_id"]: row for row in right}
    pairs = [(row, right_by_id[row["task_id"]]) for row in left if row["task_id"] in right_by_id]
    if not pairs:
        return None
    if len(pairs) != len(task_by_id):
        raise ValueError(
            "парное сравнение неполно: найдено %d пар из %d отложенных заданий; "
            "молчаливое отбрасывание непарных прогонов смещает оценку разности"
            % (len(pairs), len(task_by_id)))
    clusters = {}
    for a, b in pairs:
        clusters.setdefault(cluster_id(task_by_id[a["task_id"]]), []).append((a, b))
    keys = sorted(clusters)
    rng = random.Random(seed)
    observed = sum((a["outcome"] == "G_OK") - (b["outcome"] == "G_OK") for a, b in pairs) / len(pairs)
    values = []
    for _ in range(samples):
        total = count = 0
        for key in rng.choices(keys, k=len(keys)):
            for a, b in clusters[key]:
                total += (a["outcome"] == "G_OK") - (b["outcome"] == "G_OK")
                count += 1
        values.append(total / count)
    values.sort()
    return dict(delta=observed, ci=[values[int(0.025 * (samples - 1))],
                                   values[int(0.975 * (samples - 1))]],
                pairs=len(pairs), clusters=len(keys))


def interval(values, level=0.95):
    if not values:
        return None
    ordered = sorted(values)
    tail = (1.0 - level) / 2.0
    return [ordered[int(tail * (len(ordered) - 1))],
            ordered[int((1.0 - tail) * (len(ordered) - 1))]]
