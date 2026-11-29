#!/usr/bin/env python3
"""Обучение логистической регрессии на iris.csv внутри Docker-контейнера.

Что делает скрипт:
  1. читает CSV из /app/data/iris.csv (только чтение);
  2. отделяет целевую колонку `target`, кодирует метки через LabelEncoder;
  3. делит данные на train/test (random_state=42, stratify=y);
  4. обучает LogisticRegression(max_iter=1000, random_state=42);
  5. считает accuracy, precision, recall, f1 (weighted), confusion matrix,
     classification report и печатает их в stdout;
  6. сохраняет модель в out/model.joblib и метрики в out/metrics.json.

Пути можно переопределить переменными окружения DATA_PATH и OUT_DIR.
"""

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ----------------------------- Настройки -----------------------------
DATA_PATH = Path(os.environ.get("DATA_PATH", "/app/data/iris.csv"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "/app/out"))
TARGET_COL = "target"
RANDOM_STATE = 42
TEST_SIZE = 0.2
# Служебные колонки-идентификаторы: они не признаки (номер строки "выдаёт" класс)
ID_LIKE_COLUMNS = {"id", "index", "idx", "unnamed: 0"}

MODEL_PATH = OUT_DIR / "model.joblib"
METRICS_PATH = OUT_DIR / "metrics.json"


def load_dataset(path: Path) -> pd.DataFrame:
    """Читает CSV и проверяет, что в нём есть целевая колонка."""
    if not path.is_file():
        sys.exit(f"[ОШИБКА] Файл с данными не найден: {path}\n"
                 f"Смонтируйте папку data: -v \"$(pwd)/data:/app/data:ro\"")
    df = pd.read_csv(path)
    if df.empty:
        sys.exit(f"[ОШИБКА] В файле {path} нет строк с данными.")
    if TARGET_COL not in df.columns:
        sys.exit(f"[ОШИБКА] В датасете нет колонки '{TARGET_COL}'. "
                 f"Найдены колонки: {list(df.columns)}")
    if df.isnull().any().any():
        print("[ВНИМАНИЕ] Найдены пропуски: строки с NaN будут удалены.")
        df = df.dropna().reset_index(drop=True)
    return df


def main() -> None:
    # ---------- 1. Данные ----------
    df = load_dataset(DATA_PATH)
    print("=" * 60)
    print("ОБУЧЕНИЕ ЛОГИСТИЧЕСКОЙ РЕГРЕССИИ")
    print("=" * 60)
    print(f"Датасет: {DATA_PATH}  |  строк: {len(df)}, колонок: {df.shape[1]}")

    features = df.drop(columns=[TARGET_COL])
    id_cols = [c for c in features.columns if str(c).strip().lower() in ID_LIKE_COLUMNS]
    if id_cols:
        print(f"[ВНИМАНИЕ] Служебные колонки исключены из признаков: {id_cols}")
    features = features.drop(columns=id_cols)
    X = features.select_dtypes(include=[np.number])
    skipped = [c for c in features.columns if c not in X.columns]
    if skipped:
        print(f"[ВНИМАНИЕ] Нечисловые колонки пропущены: {skipped}")
    if X.shape[1] == 0:
        sys.exit("[ОШИБКА] В датасете нет числовых признаков.")
    print(f"Признаки ({X.shape[1]}): {list(X.columns)}")

    # LabelEncoder безопасен всегда: и для строк ('setosa'), и для чисел (0, 1, 2)
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET_COL])
    class_names = [str(c) for c in le.classes_]
    print(f"Классы ({len(class_names)}): {class_names}")

    # ---------- 2. Train / test ----------
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
    except ValueError as exc:
        # Например, в каком-то классе всего 1 объект: стратификация невозможна
        print(f"[ВНИМАНИЕ] Стратификация невозможна ({exc}); делю без stratify.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
    print(f"Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ---------- 3. Модель ----------
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # ---------- 4. Метрики ----------
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    # labels фиксирует полный набор классов, даже если в тесте встретились не все
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    report_text = classification_report(
        y_test, y_pred, labels=labels, target_names=class_names, zero_division=0
    )
    report_dict = classification_report(
        y_test, y_pred, labels=labels, target_names=class_names, zero_division=0,
        output_dict=True,
    )

    # ---------- 5. Вывод в stdout ----------
    print("\n" + "-" * 60)
    print("МЕТРИКИ КАЧЕСТВА (на тестовой выборке, average='weighted')")
    print("-" * 60)
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("\nConfusion matrix (строки: истина, столбцы: предсказание):")
    print(pd.DataFrame(cm, index=class_names, columns=class_names).to_string())
    print("\nClassification report:")
    print(report_text)

    # ---------- 6. Сохранение артефактов ----------
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Сохраняем модель вместе с LabelEncoder, чтобы потом можно было декодировать метки
    joblib.dump(model, MODEL_PATH)
    joblib.dump(le, OUT_DIR / "label_encoder.joblib")

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classes": class_names,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("-" * 60)
    print(f"Модель сохранена : {MODEL_PATH}")
    print(f"Метрики сохранены: {METRICS_PATH}")
    print("Готово.")


if __name__ == "__main__":
    main()
