#!/usr/bin/env bash
# МАГМА - односкриптовый запуск эксперимента (Arch Linux и др. дистрибутивы).
# Использование:
#   ./run.sh                      имитационный эксперимент (без БЯМ, ~2 мин)
#   ./run.sh --mode live          live-эксперимент на локальной Ollama
#   ./run.sh --mode live --quick  ускоренный live (меньше проб и прогонов)
#   ./run.sh --runs 20000         своё число прогонов Монте-Карло
# Результаты: results/results.md (+ results.json, fig_*.svg)
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
    echo "Ошибка: не найден python3. На Arch: sudo pacman -S python" >&2
    exit 1
fi
"$PY" - <<'CHK' || exit 1
import sys
if sys.version_info < (3, 9):
    print("Ошибка: нужен python >= 3.9, найден %s" % sys.version)
    sys.exit(1)
CHK

# внешние зависимости не требуются: только стандартная библиотека Python
echo "== МАГМА: запуск эксперимента =="
"$PY" run_experiment.py "$@"
echo
echo "Результат: $(pwd)/results/results.md"
