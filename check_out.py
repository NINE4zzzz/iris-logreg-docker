#!/usr/bin/env python3
"""Проверка артефактов обучения (запускается verify.sh внутри образа).

Проверяет, что в out/ лежат корректные model.joblib и metrics.json:
  - metrics.json содержит все обязательные поля, значения метрик в [0, 1];
  - confusion matrix квадратная, её сумма равна размеру тестовой выборки;
  - модель загружается и работает на данных из data/iris.csv.

Пути берутся из переменных окружения OUT_DIR и DATA_PATH
(по умолчанию /app/out и /app/data/iris.csv).
"""

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

OUT_DIR = Path(os.environ.get("OUT_DIR", "/app/out"))
DATA_PATH = Path(os.environ.get("DATA_PATH", "/app/data/iris.csv"))
REQUIRED = ["accuracy", "precision", "recall", "f1", "confusion_matrix", "classification_report"]

failed = False


def check(condition: bool, text: str) -> None:
    """Печатает результат одной проверки и запоминает, если она не прошла."""
    global failed
    print(f"  {'OK  ' if condition else 'FAIL'} {text}")
    if not condition:
        failed = True


def main() -> None:
    model_path, metrics_path = OUT_DIR / "model.joblib", OUT_DIR / "metrics.json"
    check(model_path.is_file() and model_path.stat().st_size > 0, "out/model.joblib существует и не пустой")
    check(metrics_path.is_file() and metrics_path.stat().st_size > 0, "out/metrics.json существует и не пустой")
    if failed:
        sys.exit(1)

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    check(all(k in metrics for k in REQUIRED), f"в metrics.json есть поля: {', '.join(REQUIRED)}")

    scalars = [metrics.get(k) for k in ("accuracy", "precision", "recall", "f1")]
    check(all(isinstance(v, float) and 0.0 <= v <= 1.0 for v in scalars),
          "accuracy / precision / recall / f1 — числа в диапазоне [0, 1]")

    cm = np.array(metrics.get("confusion_matrix", []))
    check(cm.ndim == 2 and cm.shape[0] == cm.shape[1], f"confusion_matrix квадратная, форма {cm.shape}")
    if "n_test" in metrics:
        check(int(cm.sum()) == metrics["n_test"], f"сумма confusion_matrix = {int(cm.sum())} = размеру теста")

    model = joblib.load(model_path)
    check(hasattr(model, "predict"), f"модель загружается: {type(model).__name__}")

    if DATA_PATH.is_file():
        df = pd.read_csv(DATA_PATH)
        X = df.drop(columns=["target"]).select_dtypes(include=[np.number])
        pred = model.predict(X)
        check(len(pred) == len(df), f"модель делает предсказания на {len(df)} строках")
        check(model.n_features_in_ == X.shape[1], f"число признаков модели = {X.shape[1]}")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
