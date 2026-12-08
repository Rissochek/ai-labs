"""Общие утилиты для лабораторных работ 1-5.

Модуль намеренно не прячет препроцессинг в "магию": всё, что влияет на
качество, вызывается явно из ноутбуков, чтобы решения можно было обосновать.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "labs" / "data"
RESULTS = ROOT / "labs" / "results"

RANDOM_STATE = 42


# --------------------------------------------------------------------------
# Загрузка данных
# --------------------------------------------------------------------------

def load_aps() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """APS Failure at Scania Trucks (UCI 421).

    Классификация: предсказать отказ компонента грузовика (`pos`).
    Возвращает train/test, целевая — бинарная, 1 = отказ.
    """
    train = pd.read_csv(DATA / "aps_failure_training_set.csv", skiprows=20, na_values="na")
    test = pd.read_csv(DATA / "aps_failure_test_set.csv", skiprows=20, na_values="na")

    y_train = train.pop("class").map({"neg": 0, "pos": 1}).astype("int8")
    y_test = test.pop("class").map({"neg": 0, "pos": 1}).astype("int8")
    return train, y_train, test, y_test


def load_pedalme(rich: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Pedal Me Bicycle Deliveries (UCI 847).

    Регрессия: спрос на доставку грузовым велосипедом.

    Исходные данные — панель «15 локаций × 36 недель». Для табличной
    постановки строятся лаговые признаки по каждой локации: спрос недели
    t-1 и t-2. Без лагов задача вырождается (модель видит только номер
    недели и локацию), с ними появляется реальная динамика.

    `rich=True` добавляет лаги 3-4 недели и скользящее среднее по трём
    предыдущим неделям. Скользящие статистики считаются через
    `groupby(...).transform(lambda s: s.shift(1).rolling(3).mean())`:
    вариант `groupby(...).shift(1).rolling(3)`, применённый к SeriesGroupBy,
    считает окно через границы локаций и даёт утечку между рядами.
    """
    df = pd.read_csv(DATA / "pedalme_features.csv").drop(columns=["Unnamed: 0"])
    df = df.sort_values(["week", "location"]).reset_index(drop=True)

    by_loc = df.groupby("location")["demand"]
    df["demand_lag1"] = by_loc.shift(1)
    df["demand_lag2"] = by_loc.shift(2)
    df["week_sin"] = np.sin(2 * np.pi * df["week"] / 53)
    df["week_cos"] = np.cos(2 * np.pi * df["week"] / 53)

    if rich:
        df["demand_lag3"] = by_loc.shift(3)
        df["demand_lag4"] = by_loc.shift(4)
        df["demand_roll3"] = df.groupby("location")["demand"].transform(
            lambda s: s.shift(1).rolling(3).mean()
        )

    df = df.dropna().reset_index(drop=True)
    y = df.pop("demand").astype(float)
    df = df.drop(columns=["year"])
    return df, y


# --------------------------------------------------------------------------
# Метрики
# --------------------------------------------------------------------------

def classification_report_dict(y_true, y_pred, y_score=None) -> dict:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_pos": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision_pos": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_pos": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }
    if y_score is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
    return {k: round(v, 4) for k, v in out.items()}


def regression_report_dict(y_true, y_pred) -> dict:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


# --------------------------------------------------------------------------
# Сохранение результатов
# --------------------------------------------------------------------------

@dataclass
class Result:
    lab: str
    dataset: str
    task: str
    model: str
    stage: str          # baseline / improved / custom
    metrics: dict
    seconds: float

    def save(self) -> None:
        RESULTS.mkdir(parents=True, exist_ok=True)
        path = RESULTS / "metrics.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(self), ensure_ascii=False) + "\n")


def record(lab, dataset, task, model, stage, metrics, seconds) -> None:
    Result(lab, dataset, task, model, stage, metrics, round(seconds, 2)).save()


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
        return False
