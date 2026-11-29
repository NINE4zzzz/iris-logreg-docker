#!/usr/bin/env bash
# Автоматическая проверка проекта: собирает образ, запускает контейнер и проверяет
# все требования задания. Запуск (из папки проекта):  bash verify.sh
# Windows: запускайте из Git Bash или WSL. Нужен только Docker.
set -euo pipefail

cd "$(dirname "$0")"
export MSYS_NO_PATHCONV=1          # Git Bash на Windows не должен "портить" пути вида /app/data
IMAGE="${IMAGE:-ml-trainer}"
LOG="$(mktemp)"
trap 'rm -f "$LOG"' EXIT

step() { printf '\n\033[1m[%s] %s\033[0m\n' "$1" "$2"; }
ok()   { printf '  \033[32mOK\033[0m   %s\n' "$1"; }
fail() { printf '  \033[31mFAIL\033[0m %s\n' "$1"; exit 1; }

checksum() {
  if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

run_train() { # аргументы: дополнительные ключи docker run
  docker run --rm "$@" "$IMAGE"
}

step 1/8 "Docker доступен"
docker info >/dev/null 2>&1 || fail "Docker не запущен (запустите Docker Desktop / сервис docker)"
ok "демон Docker отвечает"

step 2/8 "Структура проекта"
for f in Dockerfile requirements.txt train.py data/iris.csv; do
  [ -f "$f" ] || fail "нет файла $f"
done
mkdir -p out
ok "Dockerfile, requirements.txt, train.py, data/iris.csv на месте"

step 3/8 "Сборка образа: docker build -t $IMAGE ."
docker build -q -t "$IMAGE" . >/dev/null || fail "сборка образа не удалась"
ok "образ $IMAGE собран"

step 4/8 "В образе есть train.py, но нет data/ и out/ с вашими файлами"
docker run --rm --entrypoint sh "$IMAGE" -c \
  'test -f /app/train.py && test -d /app/out && test -z "$(ls -A /app/out)" && test ! -e /app/data/iris.csv' \
  || fail "в образ попали лишние файлы или нет train.py / папки /app/out"
ok "/app/train.py есть, /app/out пустая, /app/data/iris.csv в образ не скопирован"

step 5/8 "Запуск с монтированием: data (read-only) и out (запись)"
rm -rf out && mkdir -p out
BEFORE="$(checksum data/iris.csv)"
run_train -v "$(pwd)/data:/app/data:ro" -v "$(pwd)/out:/app/out" | tee "$LOG" >/dev/null \
  || fail "контейнер завершился с ошибкой"
for key in "Accuracy" "Precision" "Recall" "F1-score" "Confusion matrix" "Classification report"; do
  grep -q "$key" "$LOG" || fail "в stdout нет «$key»"
  ok "в stdout есть: $key"
done

step 6/8 "Артефакты в out/ (проверка внутри образа)"
docker run --rm \
  -v "$(pwd)/data:/app/data:ro" -v "$(pwd)/out:/app/out:ro" \
  -v "$(pwd)/check_out.py:/check_out.py:ro" \
  --entrypoint python "$IMAGE" /check_out.py || fail "артефакты некорректны"

step 7/8 "data действительно только для чтения и не изменилась"
if docker run --rm -v "$(pwd)/data:/app/data:ro" --entrypoint sh "$IMAGE" -c 'touch /app/data/probe' 2>/dev/null; then
  fail "запись в data/ внутри контейнера прошла — монтирование не read-only"
fi
ok "запись в /app/data блокируется (:ro)"
[ "$(checksum data/iris.csv)" = "$BEFORE" ] || fail "iris.csv изменился"
ok "контрольная сумма iris.csv не изменилась"
[ ! -e data/probe ] || fail "в data/ появился посторонний файл"

step 8/8 "Работа без смонтированной out/ и повторный запуск"
run_train -v "$(pwd)/data:/app/data:ro" >/dev/null || fail "запуск без монтирования out/ завершился ошибкой"
ok "без монтирования out/ скрипт не падает (пишет в /app/out внутри контейнера)"
run_train -v "$(pwd)/data:/app/data:ro" -v "$(pwd)/out:/app/out" >/dev/null || fail "повторный запуск упал"
ok "повторный запуск перезаписывает результаты без ошибок"

printf '\n\033[1;32mВсе проверки пройдены.\033[0m Результаты лежат в папке out/\n'
