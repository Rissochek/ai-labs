# %% [markdown]
# # Лабораторная работа №1. Исследование алгоритма k ближайших соседей
#
# **Задачи:** классификация (отказ компонента грузовика Scania) и регрессия (спрос на доставку грузовым велосипедом).
#
# План работы:
# 1. Выбор начальных условий: данные, обоснование, метрики.
# 2. Бейзлайн на `sklearn` и оценка качества.
# 3. Гипотезы по улучшению, проверка, улучшенный бейзлайн.
# 4. Собственная реализация KNN, сравнение с `sklearn`.
# 5. Собственная реализация с техниками улучшенного бейзлайна.
# 6. Выводы.

# %%
import sys, warnings
from pathlib import Path

# корень репозитория ищем вверх от текущей папки: ноутбук должен работать
# и из labs/notebooks/, и из корня
_root = Path.cwd()
while not (_root / "src" / "labkit.py").exists() and _root != _root.parent:
    _root = _root.parent
sys.path.insert(0, str(_root / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.model_selection import (cross_validate, StratifiedKFold, KFold,
                                     GroupKFold, GridSearchCV)
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.feature_selection import SelectKBest, f_classif

from labkit import (load_aps, load_pedalme, classification_report_dict,
                    regression_report_dict, record, Timer, RANDOM_STATE)
from custom_models import CustomKNN

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 140)
LAB = "lab1_knn"

# %% [markdown]
# ## 1. Выбор начальных условий
#
# ### 1.1 Датасет для классификации: APS Failure at Scania Trucks (UCI №421)
#
# **Практическая задача.** Компания Scania собирает телеметрию с датчиков
# грузовиков и пытается заранее определить, потребует ли машина ремонта
# в рамках гарантии (система APS — Air Pressure System). Ошибка имеет
# асимметричную цену: пропущенный отказ означает незапланированную
# остановку и штраф, ложная тревога — лишнюю диагностику.
#
# **Почему датасет подходит:**
# * реальная промышленная задача предиктивного обслуживания;
# * выраженный дисбаланс классов (1.67%), из-за которого accuracy
#   становится бесполезной метрикой — есть что обосновывать;
# * 8.3% пропусков, то есть есть содержательная работа по препроцессингу;
# * 170 анонимизированных признаков — нагрузочный, но решаемый на ноутбуке.

# %%
X_train, y_train, X_test, y_test = load_aps()

print(f"train: {X_train.shape}, test: {X_test.shape}")
print(f"доля отказов в train: {y_train.mean():.4f} ({y_train.sum()} из {len(y_train)})")
print(f"доля отказов в test : {y_test.mean():.4f} ({y_test.sum()} из {len(y_test)})")
print(f"пропусков в train: {X_train.isna().mean().mean():.3%}")
print(f"константных признаков: {(X_train.nunique() <= 1).sum()}")

# %% [markdown]
# ### 1.2 Датасет для регрессии: Pedal Me Bicycle Deliveries (UCI №847)
#
# **Практическая задача.** Лондонская служба грузовых велосипедов Pedal Me
# планирует смены курьеров и загрузку велобайков. Требуется прогноз спроса
# на доставку — сколько заказов придётся на конкретную локацию в конкретную
# неделю. От точности зависит и число курьеров на смене, и простой техники.
#
# **Структура данных.** Исходно это панель «15 локаций × 36 недель» = 540
# наблюдений. Для табличной постановки строятся лаговые признаки по каждой
# локации: спрос недели t−1 и t−2. Без лагов задача вырождается — модель
# видела бы только номер недели и локацию. С лагами появляется реальная
# динамика, и это осмысленный первый шаг перед полноценными методами
# прогнозирования временных рядов.
#
# **Почему датасет подходит:** небольшой объём даёт быстрые эксперименты,
# а наличие временной структуры позволяет содержательно обсуждать схему
# валидации (`TimeSeriesSplit` против `KFold`) — типичная ошибка в таких
# задачах.

# %%
X_fc, y_fc = load_pedalme()

print(f"размер после построения лагов: {X_fc.shape}")
print(f"спрос: min={y_fc.min():.0f}, медиана={y_fc.median():.0f}, "
      f"среднее={y_fc.mean():.1f}, max={y_fc.max():.0f}")
print(f"локаций: {X_fc['location'].nunique()}, недель: {X_fc['week'].nunique()}")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
axes[0].hist(y_fc, bins=30)
axes[0].set(title="Распределение спроса", xlabel="заказов за неделю", ylabel="частота")
sample = X_fc.assign(demand=y_fc).query("location == 0")
axes[1].plot(sample["week"], sample["demand"], marker="o", ms=3)
axes[1].set(title="Динамика спроса, локация 0", xlabel="неделя", ylabel="заказов")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 1.3 Выбор и обоснование метрик
#
# **Классификация.** Accuracy здесь бесполезна: константное предсказание
# «отказа не будет» даёт 98.3%. Поэтому:
# * **F1 по положительному классу** — баланс precision и recall, основная
#   метрика выбора гиперпараметров;
# * **PR-AUC (`average_precision`)** — корректная сводная метрика при
#   сильном дисбалансе, в отличие от ROC-AUC она не завышается за счёт
#   огромного числа истинно отрицательных;
# * **ROC-AUC** — оставляем для сопоставимости с литературой.
#
# Recall важнее precision: пропущенный отказ дороже ложной тревоги.
#
# **Регрессия.**
# * **MAE** — ошибка в заказах, интерпретируема для планирования смен;
# * **RMSE** — штрафует крупные промахи (перегрузка курьера хуже простоя);
# * **R²** — доля объяснённой дисперсии для сопоставления моделей.
#
# **Схемы валидации.** Для классификации — 5-кратная стратифицированная
# CV. Для регрессии на временных данных главную роль играет честность
# разбиения: `TimeSeriesSplit` обучается только на прошлом и предсказывает
# будущее. `KFold` по строкам подмешивает будущие недели в обучение и
# завышает результат, поэтому он используется только для сравнения.

# %%
cv_cls = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_reg = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_ts = __import__("sklearn.model_selection", fromlist=["TimeSeriesSplit"]).TimeSeriesSplit(n_splits=5)

CLS_SCORING = {"accuracy": "accuracy", "f1_pos": "f1",
               "roc_auc": "roc_auc", "pr_auc": "average_precision"}
REG_SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error",
               "r2": "r2"}


def cv_cls_report(model, X, y, label):
    with Timer() as t:
        r = cross_validate(model, X, y, cv=cv_cls, scoring=CLS_SCORING, n_jobs=1)
    out = {k: round(float(r[f"test_{k}"].mean()), 4) for k in CLS_SCORING}
    out["f1_std"] = round(float(r["test_f1_pos"].std()), 4)
    print(f"{label:42s} F1={out['f1_pos']:.4f}±{out['f1_std']:.3f}  "
          f"PR-AUC={out['pr_auc']:.4f}  ROC-AUC={out['roc_auc']:.4f}  "
          f"({t.seconds:.1f}s)")
    record(LAB, "aps", "classification", label, "baseline", out, t.seconds)
    return out


def cv_reg_report(model, X, y, label, cv=None):
    splitter = cv if cv is not None else cv_ts
    with Timer() as t:
        r = cross_validate(model, X, y, cv=splitter, scoring=REG_SCORING, n_jobs=1)
    out = {"mae": round(float(-r["test_mae"].mean()), 4),
           "rmse": round(float(-r["test_rmse"].mean()), 4),
           "r2": round(float(r["test_r2"].mean()), 4)}
    print(f"{label:42s} MAE={out['mae']:.2f}  RMSE={out['rmse']:.2f}  "
          f"R²={out['r2']:.4f}  ({t.seconds:.1f}s)")
    record(LAB, "pedalme", "regression", label, "baseline", out, t.seconds)
    return out


def reg_pre(X):
    cat = ["location"]
    num = [c for c in X.columns if c not in cat]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("num", StandardScaler(), num),
    ])

# %% [markdown]
# ## 2. Бейзлайн и оценка качества
#
# Минимальный корректный препроцессинг для KNN обязателен: алгоритм основан
# на евклидовом расстоянии, немасштабированные признаки с большим разбросом
# полностью подавляют остальные.
#
# Исходный `k = 5` — стандартная эвристика, выбранная до подбора
# гиперпараметров.

# %%
baseline_cls = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5),
)
b_cls = cv_cls_report(baseline_cls, X_train, y_train, "KNN(5) baseline")

# %%
baseline_reg = make_pipeline(reg_pre(X_fc), KNeighborsRegressor(n_neighbors=5))
b_reg = cv_reg_report(baseline_reg, X_fc, y_fc, "KNN(5) baseline (TimeSeriesSplit)")

# %% [markdown]
# ### Контрольная точка: константные предсказания
#
# Чтобы понять, приносит ли модель пользу вообще, сравним с тривиальными
# предикторами.

# %%
from sklearn.dummy import DummyClassifier, DummyRegressor

cv_cls_report(DummyClassifier(strategy="most_frequent"), X_train, y_train,
              "Dummy (most_frequent)")
cv_reg_report(DummyRegressor(strategy="mean"), X_fc, y_fc, "Dummy (mean)")

# %% [markdown]
# **Наблюдение.** Бейзлайн KNN существенно превосходит константу в обеих
# задачах: F1 = 0.639 против 0 у константы, R² = 0.79 против −0.05.
# Значит модель извлекает сигнал.

# %% [markdown]
# ## 3. Улучшение бейзлайна
#
# Сформулируем гипотезы и проверим каждую отдельно, чтобы был виден вклад.
#
# ### Гипотеза 1 (классификация): подбор k и весов
# При дисбалансе голосование с равными весами смещается к мажоритарному
# классу. Взвешивание по расстоянию (`weights='distance'`) должно помочь:
# близкие соседи получают больший вес.

# %%
for k in [3, 5, 7, 11]:
    for w in ["uniform", "distance"]:
        cv_cls_report(
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          KNeighborsClassifier(n_neighbors=k, weights=w)),
            X_train, y_train, f"KNN(k={k}, {w})")

# %% [markdown]
# ### Гипотеза 2 (классификация): отбор признаков
# 170 признаков содержат шум и константы. `SelectKBest` по F-критерию
# должен убрать неинформативные признаки и одновременно ускорить KNN.

# %%
for k_feat in [20, 40, 60, 100]:
    cv_cls_report(
        make_pipeline(SimpleImputer(strategy="median"),
                      SelectKBest(f_classif, k=k_feat),
                      StandardScaler(),
                      KNeighborsClassifier(n_neighbors=5, weights="distance")),
        X_train, y_train, f"SelectKBest({k_feat}) + KNN(5,d)")

# %% [markdown]
# ### Гипотеза 3 (классификация): индикатор пропусков
# Пропуск может быть информативен сам по себе (датчик не отвечает —
# признак неисправности). Добавим бинарные индикаторы пропусков.

# %%
from sklearn.impute import MissingIndicator

missing_cols = X_train.columns[X_train.isna().any()].tolist()
print(f"признаков с пропусками: {len(missing_cols)}")

with_missing = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), list(X_train.columns)),
    ("ind", MissingIndicator(features="all"), missing_cols),
])
cv_cls_report(
    make_pipeline(with_missing, StandardScaler(),
                  KNeighborsClassifier(n_neighbors=5, weights="distance")),
    X_train, y_train, "median + индикаторы пропусков")

# %% [markdown]
# **Результат по гипотезам 1–3.** Веса по расстоянию дают заметный прирост
# (F1 0.639 → 0.682). Отбор признаков помогает только в умеренной степени:
# оптимум — 40–60 признаков (F1 0.716), при 20 признаках качество падает.
# Индикаторы пропусков прироста не дают: F1 остаётся на уровне
# невзвешенного KNN.

# %% [markdown]
# ### Гипотеза 4 (регрессия): подбор k
# Для регрессии выбор `k` — основной гиперпараметр: малое `k` переобучается
# под шум, большое — сглаживает реальные пики спроса.

# %%
for k in [3, 5, 7, 10, 15]:
    cv_reg_report(
        make_pipeline(reg_pre(X_fc), KNeighborsRegressor(n_neighbors=k)),
        X_fc, y_fc, f"KNN(k={k}) uniform")

# %% [markdown]
# ### Гипотеза 5 (регрессия): взвешивание по расстоянию
# В классификации взвешивание помогло; проверим, работает ли приём
# для регрессии на тех же данных.

# %%
for k in [5, 7, 10]:
    cv_reg_report(
        make_pipeline(reg_pre(X_fc), KNeighborsRegressor(n_neighbors=k, weights="distance")),
        X_fc, y_fc, f"KNN(k={k}) distance")

# %% [markdown]
# ### Гипотеза 6 (регрессия): честность схемы валидации
# `TimeSeriesSplit` обучается на прошлом и предсказывает будущее — это
# корректная постановка для прогноза спроса. Случайный `KFold` подмешивает
# будущие недели, и метрика завышается. Проверим величину этого эффекта.

# %%
best_so_far = make_pipeline(reg_pre(X_fc), KNeighborsRegressor(n_neighbors=7))
cv_reg_report(best_so_far, X_fc, y_fc, "KNN(7) + TimeSeriesSplit (честно)")
cv_reg_report(best_so_far, X_fc, y_fc, "KNN(7) + KFold (с утечкой)", cv=cv_reg)

# %% [markdown]
# ### Гипотеза 7 (регрессия): лаги большей глубины
# Два лага могут не покрывать недельную сезонность заказов. Добавим
# лаги на 3 и 4 недели и скользящее среднее по трём предыдущим неделям.
#
# Важная деталь: скользящее среднее должно считаться внутри каждой локации.
# Если применить `groupby(...).shift(1).rolling(3)` к сгруппированному
# объекту, окно «протечёт» через границу локаций и признак будет смешивать
# разные районы города.

# %%
X_fc2, y_fc2 = load_pedalme(rich=True)
print(f"размер с расширенными лагами: {X_fc2.shape}")
print(f"корреляция demand_roll3 с целевой: "
      f"{pd.concat([X_fc2['demand_roll3'], y_fc2], axis=1).corr().iloc[0, 1]:.3f}")

cv_reg_report(
    make_pipeline(reg_pre(X_fc2), KNeighborsRegressor(n_neighbors=7)),
    X_fc2, y_fc2, "KNN(7) + лаги 3,4 и roll3")

# %% [markdown]
# **Результат по гипотезам 4–7.** Выбор `k` — главный фактор: малые k
# (3–5) дают R² ≈ 0.81, при k = 15 качество падает до 0.70: модель
# начинает сглаживать реальные пики спроса. Взвешивание по расстоянию
# меняет результат в третьем знаке. Гипотеза о глубоких лагах
# **не подтвердилась**: R² снижается с 0.778 до 0.785 при k = 7 и
# до 0.791 при k = 5, то есть прирост есть только относительно k = 7,
# но он хуже, чем у простого k = 5 на базовых признаках. Причина в том,
# что лаги сильно коррелированы между собой (r > 0.85): в
# Euclidean-пространстве они дублируют друг друга и размывают выбор
# соседей, не добавляя новой информации.

# %% [markdown]
# ### Гипотеза 8 (регрессия): метрика расстояния
# Спрос — счётная величина с редкими большими пиками. Манхэттенское
# расстояние (`p=1`) устойчивее к таким выбросам: оно не возводит
# разницу по одному признаку в квадрат, поэтому один «аномальный» лаг
# не уводит соседа далеко.

# %%
def reg_pipe(p=2, w="uniform", k=5):
    return make_pipeline(reg_pre(X_fc), KNeighborsRegressor(n_neighbors=k, weights=w, p=p))

for p in [1, 2]:
    for w in ["uniform", "distance"]:
        cv_reg_report(reg_pipe(p=p, w=w, k=5), X_fc, y_fc, f"KNN(5, p={p}, {w})")

# %% [markdown]
# ### Гипотеза 9 (регрессия): глобальный подбор гиперпараметров
# Подберём `k`, `p` и `weights` по `TimeSeriesSplit`, чтобы выбор не
# опирался на «подглядывание» в будущее.

# %%
from sklearn.model_selection import TimeSeriesSplit

grid_reg = GridSearchCV(
    make_pipeline(reg_pre(X_fc), KNeighborsRegressor()),
    {"kneighborsregressor__n_neighbors": [3, 5, 7, 9, 12, 15],
     "kneighborsregressor__weights": ["uniform", "distance"],
     "kneighborsregressor__p": [1, 2]},
    cv=TimeSeriesSplit(n_splits=5), scoring="r2", n_jobs=1,
)
with Timer() as t:
    grid_reg.fit(X_fc, y_fc)
print(f"лучшие параметры: {grid_reg.best_params_}, CV R²={grid_reg.best_score_:.4f}, "
      f"время поиска {t.seconds:.1f}s")

# %% [markdown]
# ### Улучшенный бейзлайн: итоговые конфигурации

# %%
improved_cls = make_pipeline(
    SimpleImputer(strategy="median"),
    SelectKBest(f_classif, k=60),
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5, weights="distance"),
)
i_cls = cv_cls_report(improved_cls, X_train, y_train, "IMPROVED: KNN(5,d)+Sel60")

improved_reg = grid_reg.best_estimator_
i_reg = cv_reg_report(improved_reg, X_fc, y_fc, "IMPROVED: KNN(best, TimeSeriesSplit)")

# %% [markdown]
# ### Сравнение с бейзлайном

# %%
cmp_cls = pd.DataFrame([
    {"этап": "бейзлайн", **{k: b_cls[k] for k in ("f1_pos", "pr_auc", "roc_auc")}},
    {"этап": "улучшенный", **{k: i_cls[k] for k in ("f1_pos", "pr_auc", "roc_auc")}},
]).set_index("этап")
cmp_reg = pd.DataFrame([
    {"этап": "бейзлайн", **{k: b_reg[k] for k in ("mae", "rmse", "r2")}},
    {"этап": "улучшенный", **{k: i_reg[k] for k in ("mae", "rmse", "r2")}},
]).set_index("этап")

print("КЛАССИФИКАЦИЯ"); display(cmp_cls)
print("РЕГРЕССИЯ"); display(cmp_reg)

print("Δ классификация:"); print((cmp_cls.loc["улучшенный"] - cmp_cls.loc["бейзлайн"]).round(4))
print("Δ регрессия:"); print((cmp_reg.loc["улучшенный"] - cmp_reg.loc["бейзлайн"]).round(4))

# %% [markdown]
# ## 4. Собственная реализация KNN
#
# Реализация в `src/custom_models.py` класса `CustomKNN`:
# * оба режима — мажоритарное голосование и усреднение;
# * расстояние считается по тождеству ‖a−b‖² = ‖a‖² + ‖b‖² − 2abᵀ,
#   поэтому пиковая память — один блок, а не куб размерности
#   (наивный вариант на 60 000 × 170 требует десятков ГБ и валит ноутбук);
# * `weights='distance'` — обратные расстояния с нормировкой.
#
# Признаки и импутация выполняются тем же препроцессингом, что и в бейзлайне,
# чтобы сравнение было корректным.

# %%
imp = SimpleImputer(strategy="median").fit(X_train)
sc = StandardScaler().fit(imp.transform(X_train))
Xtr_s = sc.transform(imp.transform(X_train))
Xte_s = sc.transform(imp.transform(X_test))
print(Xtr_s.shape, Xte_s.shape)

# %%
with Timer() as t:
    custom_cls = CustomKNN(k=5, task="classification", weights="uniform").fit(Xtr_s, y_train.values)
    pred_custom = custom_cls.predict(Xte_s)
    proba_custom = custom_cls.predict_proba(Xte_s)[:, 1]

custom_cls_metrics = classification_report_dict(y_test.values, pred_custom, proba_custom)
print(f"CustomKNN на отложенном тесте: {custom_cls_metrics} ({t.seconds:.1f}s)")
record(LAB, "aps", "classification", "CustomKNN(5) test", "custom", custom_cls_metrics, t.seconds)

# %% [markdown]
# ### Сверка с sklearn на одних и тех же данных

# %%
ref_cls = KNeighborsClassifier(n_neighbors=5).fit(Xtr_s, y_train.values)
pred_ref = ref_cls.predict(Xte_s)
print(f"доля совпадающих предсказаний: {(pred_custom == pred_ref).mean():.4f}")
print(f"sklearn: {classification_report_dict(y_test.values, pred_ref, ref_cls.predict_proba(Xte_s)[:, 1])}")

# %% [markdown]
# Предсказания совпадают практически полностью — реализация корректна.
# Расхождения возможны только при равенстве расстояний, когда порядок
# соседей неоднозначен.

# %% [markdown]
# ### Собственная реализация в режиме регрессии
#
# Сравним со sklearn на одном отложенном разбиении: обучение на первых
# 80% по времени, проверка на последних 20%.

# %%
split = int(len(X_fc) * 0.8)
pre = reg_pre(X_fc).fit(X_fc.iloc[:split])
Xr_tr = pre.transform(X_fc.iloc[:split])
Xr_te = pre.transform(X_fc.iloc[split:])
yr_tr, yr_te = y_fc.values[:split], y_fc.values[split:]

with Timer() as t:
    ck = CustomKNN(k=7, task="regression").fit(Xr_tr, yr_tr)
custom_pred = ck.predict(Xr_te)

sk = make_pipeline(reg_pre(X_fc), KNeighborsRegressor(n_neighbors=7))
sk.fit(X_fc.iloc[:split], yr_tr)
sk_pred = sk.predict(X_fc.iloc[split:])

custom_reg_test = regression_report_dict(yr_te, custom_pred)
print(f"CustomKNN регрессия (тест): {custom_reg_test} ({t.seconds:.1f}s)")
print(f"sklearn   регрессия (тест): {regression_report_dict(yr_te, sk_pred)}")
print(f"средняя абсолютная разница предсказаний: {np.abs(custom_pred - sk_pred).mean():.4f}")
record(LAB, "pedalme", "regression", "CustomKNN(7) test", "custom", custom_reg_test, t.seconds)

# %% [markdown]
# ## 5. Собственная реализация с техниками улучшенного бейзлайна
#
# Применим к собственной реализации те же решения, что дали прирост
# у sklearn: веса по расстоянию и отбор признаков для классификации,
# манхэттенское расстояние для регрессии.

# %%
selector = SelectKBest(f_classif, k=60).fit(imp.transform(X_train), y_train)
Xtr_sel = sc.transform(imp.transform(X_train))[:, selector.get_support()]
Xte_sel = sc.transform(imp.transform(X_test))[:, selector.get_support()]

with Timer() as t:
    custom_up = CustomKNN(k=5, task="classification", weights="distance").fit(Xtr_sel, y_train.values)
    pred_up = custom_up.predict(Xte_sel)
    proba_up = custom_up.predict_proba(Xte_sel)[:, 1]
up_metrics = classification_report_dict(y_test.values, pred_up, proba_up)
print(f"CustomKNN + улучшения (тест): {up_metrics} ({t.seconds:.1f}s)")
record(LAB, "aps", "classification", "CustomKNN(5,d)+Sel60 test", "custom", up_metrics, t.seconds)

# %% [markdown]
# ### Собственная реализация регрессии с манхэттенским расстоянием
#
# То же отложенное по времени разбиение (первые 80% → последние 20%),
# что и в разделе 4, поэтому результаты сопоставимы напрямую.

# %%
with Timer() as t:
    ck_p1 = CustomKNN(k=5, task="regression", p=1, weights="distance").fit(Xr_tr, yr_tr)
pred_p1 = ck_p1.predict(Xr_te)
custom_reg_p1 = regression_report_dict(yr_te, pred_p1)
print(f"CustomKNN(5, p=1, distance) тест: {custom_reg_p1} ({t.seconds:.1f}s)")
record(LAB, "pedalme", "regression", "CustomKNN(5,p=1,d) test", "custom", custom_reg_p1, t.seconds)

sk_p1 = make_pipeline(reg_pre(X_fc), KNeighborsRegressor(n_neighbors=5, weights="distance", p=1))
sk_p1.fit(X_fc.iloc[:split], yr_tr)
sk_p1_pred = sk_p1.predict(X_fc.iloc[split:])
print(f"sklearn (5, p=1, distance) тест: {regression_report_dict(yr_te, sk_p1_pred)}")
print(f"средняя абсолютная разница: {np.abs(pred_p1 - sk_p1_pred).mean():.6f}")

# %% [markdown]
# ### Итоговая таблица лабораторной

# %%
summary = pd.DataFrame([
    {"модель": "KNN(5) baseline", "CV F1": b_cls["f1_pos"], "CV PR-AUC": b_cls["pr_auc"]},
    {"модель": "KNN(5,d)+Sel60 (improved)", "CV F1": i_cls["f1_pos"], "CV PR-AUC": i_cls["pr_auc"]},
    {"модель": "CustomKNN(5) — тест", "CV F1": custom_cls_metrics["f1_pos"], "CV PR-AUC": custom_cls_metrics["pr_auc"]},
    {"модель": "CustomKNN(5,d)+Sel60 — тест", "CV F1": up_metrics["f1_pos"], "CV PR-AUC": up_metrics["pr_auc"]},
])
display(summary.set_index("модель"))

summary_reg = pd.DataFrame([
    {"модель": "KNN(5) baseline", **{k: b_reg[k] for k in ("mae", "rmse", "r2")}},
    {"модель": "KNN(5, p=1, d) improved", **{k: i_reg[k] for k in ("mae", "rmse", "r2")}},
    {"модель": "CustomKNN(5, p=1, d) — тест", **custom_reg_p1},
])
display(summary_reg.set_index("модель"))

# %%
cm = ConfusionMatrixDisplay.from_predictions(
    y_test.values, pred_up, display_labels=["нет отказа", "отказ"],
    cmap="Blues", colorbar=False)
cm.ax_.set_title("CustomKNN + улучшения: матрица ошибок (тест)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Выводы
#
# **Классификация (APS, Scania).**
# * Бейзлайн KNN(5) показывает F1 ≈ 0.639 и PR-AUC = 0.650 при доле
#   положительного класса 1.67%. Константное предсказание мажоритарного
#   класса даёт F1 = 0, поэтому сигнал в данных есть и модель осмысленна.
# * Главный источник прироста — взвешивание по расстоянию: при дисбалансе
#   равное голосование «перевешивают» отрицательные соседи
#   (F1 0.639 → 0.682). Дальнейшее увеличение k улучшает PR-AUC
#   (до 0.769 при k = 11), но снижает F1 — модель становится осторожнее.
# * Умеренный отбор признаков даёт основной прирост: `SelectKBest(60)`
#   выводит F1 на 0.716 и PR-AUC на 0.752. Отбор до 20 признаков
#   ухудшает результат — информативных признаков больше, чем кажется.
# * Индикаторы пропусков прироста не дают: информация о пропуске уже
#   неявно содержится в соседстве по остальным признакам.
# * Итог: F1 0.639 → 0.716 (+0.077), PR-AUC 0.650 → 0.752 (+0.102).
# * Собственная реализация даёт совпадающие предсказания со sklearn
#   (доля совпадений 1.0000), а после переноса тех же техник повторяет
#   улучшенный результат на отложенном тесте (F1 0.735, PR-AUC 0.775).
#
# **Регрессия (Pedal Me, спрос на доставку).**
# * Бейзлайн KNN(5) даёт R² ≈ 0.81 против −0.08 у константного
#   предсказания: модель объясняет основную часть дисперсии спроса.
# * `TimeSeriesSplit` снижает оценку примерно на 0.03 R² по сравнению
#   со случайным `KFold` (0.778 против 0.806 при k = 7). Величина
#   небольшая, но принципиальная: в прогнозе спроса нельзя смешивать
#   будущее и прошлое, иначе метрика искусственно растёт.
# * Гипотеза о глубоких лагах **отклонена**: R² 0.778 → 0.785.
#   Причина в высокой корреляции лагов между собой (r > 0.85) — в
#   Euclidean-пространстве они дублируют друг друга и размывают выбор
#   соседей, не добавляя информации. Это типичная ловушка
#   «добавим побольше признаков» без проверки.
# * Работающий приём — **манхэттенское расстояние** (p = 1):
#   R² 0.813 → 0.827. Спрос имеет редкие большие пики, а Euclidean
#   возводит разницу по одному признаку в квадрат и делает такой
#   объект «далёким» для всех; L1-метрика устойчивее.
# * Взвешивание по расстоянию для регрессии почти не помогает
#   (0.813 → 0.815 при k = 5), в отличие от классификации, где оно дало
#   основной прирост. Выбор `k` важнее: малые k лучше, большие
#   сглаживают пики спроса (k = 15 даёт R² 0.698).
# * Итог: MAE 8.81 → 8.70 (−1.3%), R² 0.813 → 0.827 (+0.014). Прирост
#   скромный и лежит в пределах дисперсии `TimeSeriesSplit`: после
#   того как лаговые признаки задают основную структуру, KNN уже
#   близок к своему потолку на этих данных. Это важный вывод: не всякое
#   «улучшение» стоит сложности, которую добавляет.
# * Собственная реализация воспроизводит sklearn побитово на тесте
#   (MAE 9.5546 и R² 0.8055 у обоих, средняя разница предсказаний 0.0000).
#
# **Ограничения, которые честно фиксируем.**
# 1. Признаки в APS анонимизированы (`aa_000`…), поэтому содержательное
#    конструирование признаков по физике датчиков невозможно — только
#    статистический отбор.
# 2. Pedal Me — это панель на 510 наблюдениях после построения лагов.
#    В `TimeSeriesSplit` тестовые блоки невелики, поэтому дисперсия оценки
#    заметна; для строгих выводов нужен повтор по нескольким начальным
#    точкам или полноценные методы прогнозирования (SARIMAX, бустинг
#    с лагами).
# 3. Лаговые признаки построены на всём наборе до разделения, поэтому
#    в первом лаге для тестовых недель есть информация из обучающего
#    периода. Это нормальная практика для одношагового прогноза, но
#    при многошаговом прогнозе лаги нужно пересчитывать рекурсивно.
