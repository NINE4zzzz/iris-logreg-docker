<div align="center">

# 🌸 iris-logreg-docker

**Обучение логистической регрессии на датасете Iris в изолированном Docker-контейнере**

Один `docker run` — и в папке `out/` лежат обученная модель и метрики качества.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.2.3-150458?logo=pandas&logoColor=white)

[Быстрый старт](#-быстрый-старт) ·
[Как это работает](#-как-это-работает) ·
[Результат](#-результат) ·
[Проверка](#-проверка) ·
[Настройка](#%EF%B8%8F-настройка) ·
[Проблемы](#-возможные-проблемы)

</div>

---

## ✨ Возможности

- 🐳 **Воспроизводимость.** Версии всех зависимостей закреплены, `random_state=42` зафиксирован, метрики одинаковы при каждом запуске.
- 🔒 **Безопасная работа с данными.** Датасет монтируется только для чтения (`:ro`), контейнер не может его изменить.
- 🪶 **Чистый образ.** В образ попадает только `train.py`. Данные и результаты не вшиваются, а подключаются при запуске.
- 📊 **Полный набор метрик.** Accuracy, Precision, Recall, F1, матрица ошибок и classification report выводятся в stdout и сохраняются в JSON.
- 🧪 **Автопроверка.** Скрипт `verify.sh` за один запуск проходит 8 шагов и проверяет, что всё работает как задумано.
- 🛡️ **Понятные ошибки.** Нет файла, нет колонки `target`, есть пропуски или служебные колонки: скрипт объяснит, что не так.

## 🚀 Быстрый старт

Нужен только установленный [Docker](https://docs.docker.com/get-docker/).

```bash
# 1. Собрать образ
docker build -t ml-trainer .

# 2. Запустить обучение
docker run --rm \
  -v "$(pwd)/data:/app/data:ro" \
  -v "$(pwd)/out:/app/out" \
  ml-trainer
```

<details>
<summary><b>Windows (PowerShell / cmd)</b></summary>

PowerShell:

```powershell
docker build -t ml-trainer .
docker run --rm -v "${PWD}/data:/app/data:ro" -v "${PWD}/out:/app/out" ml-trainer
```

cmd: замените `${PWD}` на `%cd%`.

</details>

## 🧩 Как это работает

```mermaid
flowchart LR
    A[(data/iris.csv)] -- "read-only" --> B[train.py<br/>в контейнере]
    B --> C[LabelEncoder]
    C --> D[train / test<br/>80% / 20%]
    D --> E[LogisticRegression]
    E --> F[метрики в stdout]
    E --> G[(out/)]
    G --> H[model.joblib]
    G --> I[label_encoder.joblib]
    G --> J[metrics.json]
```

1. Скрипт читает `data/iris.csv` и отделяет целевую колонку `target`.
2. Метки кодируются через `LabelEncoder` (работает и для строк, и для чисел).
3. Данные делятся на train и test в пропорции 80/20 со стратификацией (`random_state=42`).
4. Обучается `LogisticRegression(max_iter=1000, random_state=42)`.
5. Метрики считаются на тестовой выборке (`average="weighted"`), печатаются в консоль и сохраняются вместе с моделью в `out/`.

## 📂 Структура проекта

```text
iris-logreg-docker/
├── Dockerfile          # python:3.11-slim, зависимости, копируется только train.py
├── requirements.txt    # точные версии numpy, pandas, scikit-learn, joblib
├── train.py            # обучение, метрики, сохранение артефактов
├── data/
│   └── iris.csv        # датасет (150 строк, 4 признака + target), монтируется :ro
├── out/                # результаты обучения, монтируется на запись
├── verify.sh           # автоматическая проверка всех требований
├── check_out.py        # вспомогательный скрипт для verify.sh
└── README.md
```

## 📊 Результат

После запуска в консоли появится:

```text
Accuracy : 0.9667
Precision: 0.9697
Recall   : 0.9667
F1-score : 0.9666

Confusion matrix (строки: истина, столбцы: предсказание):
    0  1   2
0  10  0   0
1   0  9   1
2   0  0  10
```

В папке `out/` появятся три файла:

| Файл | Содержимое |
|------|-----------|
| `model.joblib` | обученная `LogisticRegression` |
| `label_encoder.joblib` | `LabelEncoder` для обратного преобразования меток |
| `metrics.json` | `accuracy`, `precision`, `recall`, `f1`, `confusion_matrix`, `classification_report`, `classes`, `n_train`, `n_test` |

### Использование обученной модели

Версии библиотек на вашей машине должны совпадать с `requirements.txt`, иначе `joblib` может не загрузить модель.

```python
import joblib
import pandas as pd

model = joblib.load("out/model.joblib")
le = joblib.load("out/label_encoder.joblib")

X = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=["sepal_length", "sepal_width", "petal_length", "petal_width"],
)
print(le.inverse_transform(model.predict(X)))
```

## ✅ Проверка

### Автоматическая

```bash
bash verify.sh        # Linux / macOS / Git Bash / WSL
```

Скрипт проходит 8 шагов: Docker доступен → структура проекта → сборка образа → содержимое образа → запуск с `:ro` и вывод в stdout → артефакты в `out/` → неизменность `data/` → запуск без `out/` и повторный запуск. В конце он пишет **«Все проверки пройдены»**.

### Вручную

<details>
<summary><b>Таблица ручных проверок</b></summary>

| # | Что проверяем | Команда | Ожидаем |
|---|---------------|---------|---------|
| 1 | Образ собирается | `docker build -t ml-trainer .` | без ошибок, в конце `naming to ... ml-trainer` |
| 2 | В образ не попали data/out | `docker run --rm --entrypoint ls ml-trainer /app` | видны `train.py`, `requirements.txt`, пустая `out`; `data` нет |
| 3 | Запуск и вывод метрик | команда из «Быстрого старта» | в stdout: Accuracy, Precision, Recall, F1-score, Confusion matrix, Classification report |
| 4 | Артефакты созданы | `ls out` | `model.joblib`, `metrics.json`, `label_encoder.joblib` |
| 5 | JSON корректный | `python -m json.tool out/metrics.json` | читаемый JSON |
| 6 | `data` только для чтения | `docker run --rm -v "$(pwd)/data:/app/data:ro" --entrypoint sh ml-trainer -c "touch /app/data/x"` | `Read-only file system` |
| 7 | Папка `out` не нужна заранее | `docker run --rm -v "$(pwd)/data:/app/data:ro" ml-trainer` | отрабатывает без ошибок |
| 8 | Ошибка без данных понятна | `docker run --rm ml-trainer` | `[ОШИБКА] Файл с данными не найден`, код возврата 1 |

</details>

## ⚙️ Настройка

Пути можно переопределить переменными окружения:

| Переменная | По умолчанию | Назначение |
|-----------|--------------|-----------|
| `DATA_PATH` | `/app/data/iris.csv` | путь к CSV внутри контейнера |
| `OUT_DIR` | `/app/out` | папка для результатов |

```bash
docker run --rm \
  -e DATA_PATH=/app/data/other.csv \
  -v "$(pwd)/data:/app/data:ro" \
  -v "$(pwd)/out:/app/out" \
  ml-trainer
```

### Требования к CSV

- обязательна колонка `target`; остальные числовые колонки считаются признаками;
- метки классов могут быть числами или строками;
- колонки `id`, `index`, `idx`, `Unnamed: 0` и текстовые колонки в признаки не попадают (скрипт сообщит об этом в stdout);
- строки с пропусками удаляются;
- если в каком-то классе всего один объект, разбиение делается без `stratify`.

## 🛠 Возможные проблемы

<details>
<summary><b><code>permission denied</code> при записи в <code>out/</code> на Linux</b></summary>

Контейнер работает от root, поэтому обычно проблем нет. Если они всё же есть, запустите с `--user "$(id -u):$(id -g)"`.

</details>

<details>
<summary><b>Искажённые пути в Git Bash на Windows</b></summary>

Для команд вида `docker run ... --entrypoint sh -c "..."` добавьте перед командой `MSYS_NO_PATHCONV=1`, иначе пути `/app/...` будут искажены.

</details>

<details>
<summary><b><code>[ОШИБКА] Файл с данными не найден</code></b></summary>

Вы забыли смонтировать папку с данными. Добавьте в команду `-v "$(pwd)/data:/app/data:ro"`.

</details>

---

<div align="center">

Сделано с 🐍 и 🐳

</div>
