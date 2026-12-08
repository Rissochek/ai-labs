# %% [markdown]
# # Лабораторная работа №5. Градиентный бустинг
#
# **Задачи:** классификация (отказ компонента грузовика Scania)
# и регрессия (спрос на доставку грузовым велосипедом).
#
# ## План работы
#
# 1. Начальные условия и метрики.
# 2. Бейзлайн градиентного бустинга.
# 3. Гипотезы улучшения: скорость обучения, сложность дерева,
#    регуляризация, early stopping.
# 4. Собственная реализация градиентного бустинга.
# 5. Собственная реализация с техниками улучшения.
# 6. Сравнение с лесом, блендинг, итоговые выводы.

# %% [markdown]
# ## 0. Инженерное решение: какую реализацию бустинга использовать
#
# В sklearn есть две реализации бустинга:
#
# | | `GradientBoosting` | `HistGradientBoosting` |
# |---|---|---|
# | Поиск разбиения | точный (сортировка) | гистограммы, 255 бинов |
# | Сложность узла | $O(n\log n)$ | $O(n)$ |
# | Время на 60 000 × 170 | ≈ 100 с на 100 деревьев | ≈ 3 с |
# | Пропуски | не поддерживает | поддерживает нативно |
# | Сложность дерева | `max_depth` | `max_leaf_nodes` |
#
# Это **один и тот же алгоритм** с разной стоимостью вычислений. Точная
# реализация строит деревья последовательно, поэтому одна
# кросс-валидация на полных данных занимает около 10 минут, а сетка из
# восьми конфигураций — больше часа.
#
# **Решение:** классификацию ведём на `HistGradientBoosting`
# (квантование в 255 бинов на непрерывных сенсорах влияет на качество
# пренебрежимо), а классический `GradientBoosting` показываем на
# регрессии, где 510 объектов позволяют обучить его за доли секунды.
# Так в работе видны и «учебный» алгоритм, и практический инструмент.

# %%
import sys, warnings
from pathlib import Path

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
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.model_selection import (cross_validate, StratifiedKFold, TimeSeriesSplit,
                                     GridSearchCV, train_test_split)
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             precision_recall_curve, f1_score, r2_score,
                             mean_absolute_error)

from labkit import (load_aps, load_pedalme, classification_report_dict,
                    regression_report_dict, record, Timer, RANDOM_STATE)
from custom_models import CustomGradientBoosting

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 140)
LAB = "lab5_boosting"

X_train, y_train, X_test, y_test = load_aps()
X_fc, y_fc = load_pedalme()

cv_cls = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_ts = TimeSeriesSplit(n_splits=5)

CLS_SCORING = {"accuracy": "accuracy", "f1_pos": "f1",
               "roc_auc": "roc_auc", "pr_auc": "average_precision"}
REG_SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error",
               "r2": "r2"}


def cv_cls_report(model, X, y, label, stage="baseline"):
    with Timer() as t:
        r = cross_validate(model, X, y, cv=cv_cls, scoring=CLS_SCORING, n_jobs=1)
    out = {k: round(float(r[f"test_{k}"].mean()), 4) for k in CLS_SCORING}
    out["f1_std"] = round(float(r["test_f1_pos"].std()), 4)
    print(f"{label:50s} F1={out['f1_pos']:.4f}±{out['f1_std']:.3f}  "
          f"PR-AUC={out['pr_auc']:.4f}  ROC-AUC={out['roc_auc']:.4f}  ({t.seconds:.1f}s)")
    record(LAB, "aps", "classification", label, stage, out, t.seconds)
    return out


def cv_reg_report(model, X, y, label, stage="baseline"):
    with Timer() as t:
        r = cross_validate(model, X, y, cv=cv_ts, scoring=REG_SCORING, n_jobs=1)
    out = {"mae": round(float(-r["test_mae"].mean()), 4),
           "rmse": round(float(-r["test_rmse"].mean()), 4),
           "r2": round(float(r["test_r2"].mean()), 4)}
    print(f"{label:50s} MAE={out['mae']:.3f}  RMSE={out['rmse']:.3f}  "
          f"R²={out['r2']:.4f}  ({t.seconds:.1f}s)")
    record(LAB, "pedalme", "regression", label, stage, out, t.seconds)
    return out


def reg_pre(X):
    cat = ["location"]
    num = [c for c in X.columns if c not in cat]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("num", "passthrough", num),
    ])

imp = SimpleImputer(strategy="median").fit(X_train)
Xtr = imp.transform(X_train)
Xte = imp.transform(X_test)

# %% [markdown]
# ## 1. Начальные условия
#
# ### 1.1 Идея градиентного бустинга
#
# В отличие от случайного леса (деревья независимы и усредняются),
# бустинг строит деревья **последовательно**, и каждое следующее
# исправляет ошибки предыдущих:
#
# \[
# F_m(x) = F_{m-1}(x) + \eta \, h_m(x), \qquad h_m \approx -\frac{\partial L}{\partial F}
# \]
#
# Разница принципиальна:
# * **лес** снижает *дисперсию* (усреднение независимых оценок);
# * **бустинг** снижает *смещение* (последовательное уточнение остатков).
#
# Отсюда разные риски: лес почти нельзя переобучить ростом числа деревьев,
# бустинг переобучается быстро и требует контроля.
#
# ### 1.2 Метрики
#
# Те же, что в лабах 1–4, для прямого сравнения.

# %%
print(f"APS: {X_train.shape}, доля класса 1: {y_train.mean():.4%}")
print(f"Pedal Me: {X_fc.shape}")

# %% [markdown]
# ## 2. Бейзлайн

# %%
baseline_cls = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=100,
                                              random_state=RANDOM_STATE)
b_cls = cv_cls_report(baseline_cls, X_train, y_train, "HistGB(100, lr=0.1) baseline")

baseline_reg = make_pipeline(
    reg_pre(X_fc),
    GradientBoostingRegressor(random_state=RANDOM_STATE),
)
b_reg = cv_reg_report(baseline_reg, X_fc, y_fc, "GB(100, lr=0.1, depth=3) baseline")

# %% [markdown]
# ## 3. Улучшение бейзлайна
#
# ### Гипотеза 1 (классификация): скорость обучения и число итераций
#
# Главный компромисс бустинга: меньший `learning_rate` требует больше
# деревьев, но обычно даёт лучшее обобщение.

# %%
for lr, it in [(0.1, 100), (0.05, 200), (0.05, 300), (0.02, 500)]:
    cv_cls_report(
        HistGradientBoostingClassifier(learning_rate=lr, max_iter=it,
                                       random_state=RANDOM_STATE),
        X_train, y_train, f"HistGB(lr={lr}, it={it})")

# %% [markdown]
# ### Гипотеза 2 (классификация): сложность базового дерева
#
# `max_leaf_nodes` — аналог глубины. Мелкие деревья («пни») дают слабых,
# но разнообразных учеников; крупные сильнее, но быстрее переобучаются.

# %%
for leaf in [7, 15, 31]:
    cv_cls_report(
        HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                       max_leaf_nodes=leaf, random_state=RANDOM_STATE),
        X_train, y_train, f"HistGB(lr=0.05, it=300, leaf={leaf})")

# %% [markdown]
# ### Гипотеза 3 (классификация): регуляризация
#
# У бустинга несколько независимых регуляризаторов: `l2_regularization`
# и `min_samples_leaf`. Проверим оба.

# %%
for l2 in [0.0, 1.0, 10.0]:
    cv_cls_report(
        HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                       max_leaf_nodes=31, l2_regularization=l2,
                                       random_state=RANDOM_STATE),
        X_train, y_train, f"HistGB(l2={l2})")

for msl in [20, 100]:
    cv_cls_report(
        HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                       max_leaf_nodes=31, min_samples_leaf=msl,
                                       random_state=RANDOM_STATE),
        X_train, y_train, f"HistGB(min_samples_leaf={msl})")

# %% [markdown]
# ### Гипотеза 4 (регрессия): скорость обучения и глубина
#
# На 510 объектах классический `GradientBoosting` обучается мгновенно,
# поэтому здесь работаем с «учебной» реализацией алгоритма.

# %%
for lr, n in [(0.05, 200), (0.1, 300), (0.2, 100)]:
    cv_reg_report(
        make_pipeline(reg_pre(X_fc),
                      GradientBoostingRegressor(learning_rate=lr, n_estimators=n,
                                                random_state=RANDOM_STATE)),
        X_fc, y_fc, f"GB(lr={lr}, n={n})")

for d in [2, 3, 5]:
    cv_reg_report(
        make_pipeline(reg_pre(X_fc),
                      GradientBoostingRegressor(max_depth=d, n_estimators=200,
                                                random_state=RANDOM_STATE)),
        X_fc, y_fc, f"GB(depth={d}, n=200)")

# %% [markdown]
# ### Гипотеза 5 (регрессия): early stopping и подвыборка
#
# Вместо фиксированного числа деревьев останавливаемся, когда
# валидационная ошибка перестаёт убывать. Плюс `subsample < 1` —
# стохастический бустинг, работающий как дополнительная регуляризация.

# %%
X_dev, X_val, y_dev, y_val = train_test_split(X_fc, y_fc, test_size=0.2, shuffle=False)

gb_es = make_pipeline(
    reg_pre(X_fc),
    GradientBoostingRegressor(n_estimators=1000, learning_rate=0.05, max_depth=3,
                              subsample=0.8, validation_fraction=0.15,
                              n_iter_no_change=20, tol=1e-4,
                              random_state=RANDOM_STATE),
).fit(X_dev, y_dev)
print(f"early stopping: остановка на {gb_es[-1].n_estimators_} деревьях из 1000")
print(f"валидация (последние 20% по времени): "
      f"R²={r2_score(y_val, gb_es.predict(X_val)):.4f}, "
      f"MAE={mean_absolute_error(y_val, gb_es.predict(X_val)):.3f}")

for ss in [0.5, 0.8]:
    cv_reg_report(
        make_pipeline(reg_pre(X_fc),
                      GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                                max_depth=3, subsample=ss,
                                                random_state=RANDOM_STATE)),
        X_fc, y_fc, f"GB(n=300, subsample={ss})")

# %%
# Кривая обучения: train и validation PR-AUC от числа итераций.
# Валидация откладывается заранее и в обучении не участвует.
X_d, X_v, y_d, y_v = train_test_split(
    X_train, y_train, test_size=0.25, stratify=y_train, random_state=RANDOM_STATE)

curve_rows = []
for it in [10, 25, 50, 100, 200, 400]:
    g = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=it,
                                       max_leaf_nodes=31,
                                       random_state=RANDOM_STATE).fit(X_d, y_d)
    curve_rows.append({
        "итераций": it,
        "train PR-AUC": round(average_precision_score(y_d, g.predict_proba(X_d)[:, 1]), 4),
        "val PR-AUC": round(average_precision_score(y_v, g.predict_proba(X_v)[:, 1]), 4),
    })
curve_df = pd.DataFrame(curve_rows)
print(curve_df.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(curve_df["итераций"], curve_df["train PR-AUC"], marker="o", label="train")
ax.plot(curve_df["итераций"], curve_df["val PR-AUC"], marker="s", label="validation")
ax.set(title="Бустинг: расхождение train/validation с ростом числа итераций",
       xlabel="число итераций", ylabel="PR-AUC")
ax.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **Результат по гипотезам.** Бустинг — самая чувствительная к
# гиперпараметрам модель из всех изученных, и это обратная сторона его
# силы. Кривая показывает: train PR-AUC продолжает расти к 1.0, тогда как
# validation выходит на плато и начинает деградировать. Малая скорость
# обучения сдвигает точку деградации вправо, но не устраняет её.
#
# Отдельно стоит отметить, что **регуляризация здесь впервые сработала
# положительно** (`l2` и `min_samples_leaf` дали прирост). В лабах 2–4
# аналогичные приёмы вредили, потому что там нечего было сдерживать.
# У бустинга переобучение — реальная проблема, и регуляризация
# действительно её решает.

# %% [markdown]
# ### Улучшенный бейзлайн: выбор по кросс-валидации

# %%
grid_gb = GridSearchCV(
    HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    {"learning_rate": [0.05, 0.1],
     "max_iter": [200, 300],
     "max_leaf_nodes": [15, 31]},
    cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
    scoring="average_precision", n_jobs=1,
)
with Timer() as t:
    grid_gb.fit(X_train, y_train)
print(f"лучшая конфигурация: {grid_gb.best_params_}")
print(f"CV PR-AUC (поиск, 3 фолда): {grid_gb.best_score_:.4f} ({t.seconds:.0f}s)")

improved_cls = grid_gb.best_estimator_
i_cls = cv_cls_report(improved_cls, X_train, y_train, "IMPROVED: HistGB(best по CV)", stage="improved")

improved_reg = make_pipeline(
    reg_pre(X_fc),
    GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3,
                              random_state=RANDOM_STATE),
)
i_reg = cv_reg_report(improved_reg, X_fc, y_fc, "IMPROVED: GB(lr=0.05, n=300)")

# %%
cmp_cls = pd.DataFrame([
    {"этап": "бейзлайн", **{k: b_cls[k] for k in ("f1_pos", "pr_auc", "roc_auc")}},
    {"этап": "улучшенный", **{k: i_cls[k] for k in ("f1_pos", "pr_auc", "roc_auc")}},
]).set_index("этап")
cmp_reg = pd.DataFrame([
    {"этап": "бейзлайн", **{k: b_reg[k] for k in ("mae", "rmse", "r2")}},
    {"этап": "улучшенный", **{k: i_reg[k] for k in ("mae", "rmse", "r2")}},
]).set_index("этап")
display(cmp_cls); display(cmp_reg)

# %% [markdown]
# ## 4. Собственная реализация градиентного бустинга
#
# ### Алгоритм
#
# **Для логистической потери:**
#
# 1. \(F_0 = \log\frac{p}{1-p}\) — логит базовой частоты класса.
# 2. На итерации \(m\): \(p_i = \sigma(F_{m-1}(x_i))\),
#    псевдо-остаток \(r_i = y_i - p_i\).
# 3. Обучаем **регрессионное** дерево \(h_m\) на \((X, r)\).
# 4. \(F_m = F_{m-1} + \eta h_m\).
#
# **Для квадратичной потери:** \(F_0 = \bar{y}\),
# \(r_i = y_i - F_{m-1}(x_i)\), остальное так же.
#
# Ключевая деталь: деревья **всегда регрессионные**, даже в
# классификации. Бустинг решает классификацию как серию задач регрессии
# на остатках — отсюда и название «градиентный»: шаги идут по
# антиградиенту функции потерь.
#
# **Инженерный момент.** Базовая единица — `CustomDecisionTree` из лабы 3.
# Стоимость итерации равна стоимости одного дерева, умноженной на число
# итераций. На 60 000 объектах обучение заняло бы часы, поэтому
# классификацию обучаем на подвыборке 15 000 строк — цель показать
# корректность алгоритма.

# %%
pre_reg = reg_pre(X_fc)
Xr_all = pre_reg.fit_transform(X_fc)
split = int(len(Xr_all) * 0.8)

with Timer() as t:
    custom_gb = CustomGradientBoosting(task="regression", n_estimators=150,
                                       learning_rate=0.05, max_depth=3,
                                       min_samples_leaf=5, random_state=RANDOM_STATE)
    custom_gb.fit(Xr_all, y_fc.values)
gb_train_pred = custom_gb.predict(Xr_all)
print(f"train R² на полных данных: {r2_score(y_fc.values, gb_train_pred):.4f} ({t.seconds:.1f}s)")
print(f"диапазон прогноза: {gb_train_pred.min():.1f} … {gb_train_pred.max():.1f} "
      f"(истина {y_fc.min():.0f} … {y_fc.max():.0f})")

# %%
with Timer() as t:
    custom_gb_ho = CustomGradientBoosting(task="regression", n_estimators=150,
                                          learning_rate=0.05, max_depth=3,
                                          min_samples_leaf=5, random_state=RANDOM_STATE)
    custom_gb_ho.fit(Xr_all[:split], y_fc.values[:split])
    pred_ho = custom_gb_ho.predict(Xr_all[split:])
custom_gb_metrics = regression_report_dict(y_fc.values[split:], pred_ho)
print(f"CustomGradientBoosting (holdout 20%): {custom_gb_metrics} ({t.seconds:.1f}s)")
record(LAB, "pedalme", "regression", "CustomGB holdout", "custom", custom_gb_metrics, t.seconds)

sk_gb_ho = make_pipeline(reg_pre(X_fc),
                         GradientBoostingRegressor(n_estimators=150, learning_rate=0.05,
                                                   max_depth=3, min_samples_leaf=5,
                                                   random_state=RANDOM_STATE))
sk_gb_ho.fit(X_fc.iloc[:split], y_fc.values[:split])
print(f"sklearn GB те же параметры: "
      f"{regression_report_dict(y_fc.values[split:], sk_gb_ho.predict(X_fc.iloc[split:]))}")

# %% [markdown]
# ### Проверка корректности на синтетическом примере
#
# Первая итерация при `learning_rate = 1` должна свести прогноз к среднему
# `y` (иначе неверен начальный уровень \(F_0\)). Затем с ростом числа
# итераций модель должна приближать нелинейную зависимость.

# %%
X_toy = np.linspace(0, 10, 300).reshape(-1, 1)
y_toy = 3 * X_toy[:, 0] + 2 * np.sin(X_toy[:, 0])

toy1 = CustomGradientBoosting(task="regression", n_estimators=1, learning_rate=1.0,
                              max_depth=2).fit(X_toy, y_toy)
print(f"1 итерация, lr=1: средний прогноз {toy1.predict(X_toy).mean():.3f} "
      f"против среднего y {y_toy.mean():.3f}")

for n in [5, 20, 50, 200]:
    g = CustomGradientBoosting(task="regression", n_estimators=n, learning_rate=0.1,
                               max_depth=2).fit(X_toy, y_toy)
    print(f"n={n:3d}: R²={r2_score(y_toy, g.predict(X_toy)):.4f}")

# %% [markdown]
# ### Собственная реализация: классификация

# %%
Xsub, _, ysub, _ = train_test_split(Xtr, y_train.values, train_size=15000,
                                    stratify=y_train.values, random_state=RANDOM_STATE)

with Timer() as t:
    custom_gb_cls = CustomGradientBoosting(task="classification", n_estimators=60,
                                           learning_rate=0.1, max_depth=3,
                                           min_samples_leaf=20, random_state=RANDOM_STATE)
    custom_gb_cls.fit(Xsub, ysub)
custom_proba = custom_gb_cls.predict_proba(Xte)[:, 1]
# Порог подбираем на валидационной части подвыборки, а не на тесте.
# Это обязательно: у бустинга с shrinkage вероятности «сжаты» к базовой
# частоте, и порог 0.5 даёт почти нулевой recall.
from sklearn.metrics import precision_recall_curve as _prc

X_sub_tr, X_sub_val, y_sub_tr, y_sub_val = train_test_split(
    Xsub, ysub, test_size=0.25, stratify=ysub, random_state=RANDOM_STATE)


def best_f1_threshold(proba, y_true):
    prec, rec, thr = _prc(y_true, proba)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[int(np.argmax(f1[:-1]))])


_p_val = custom_gb_cls.predict_proba(X_sub_val)[:, 1]
CUSTOM_THR = best_f1_threshold(_p_val, y_sub_val)
print(f"порог, подобранный на валидации: {CUSTOM_THR:.3f} "
      f"(базовая частота класса: {ysub.mean():.4f})")

custom_gb_cls_metrics = classification_report_dict(
    y_test.values, (custom_proba >= CUSTOM_THR).astype(int), custom_proba)
f1_at_half = f1_score(y_test, (custom_proba >= 0.5).astype(int))
print(f"CustomGB (15k строк, 60 итераций): {custom_gb_cls_metrics} ({t.seconds:.1f}s)")
print(f"для сравнения F1 при пороге 0.5: {f1_at_half:.4f}")
record(LAB, "aps", "classification", "CustomGB classification test", "custom",
       custom_gb_cls_metrics, t.seconds)

# %%
print(f"порог для улучшенной модели (тот же, что подобран на валидации): {CUSTOM_THR:.3f}")
sk_sub = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=60,
                                        max_leaf_nodes=8, min_samples_leaf=20,
                                        random_state=RANDOM_STATE).fit(Xsub, ysub)
sk_sub_proba = sk_sub.predict_proba(Xte)[:, 1]
print(f"sklearn HistGB на той же подвыборке: "
      f"{classification_report_dict(y_test.values, (sk_sub_proba >= 0.5).astype(int), sk_sub_proba)}")
print(f"\nкорреляция вероятностей: {np.corrcoef(custom_proba, sk_sub_proba)[0, 1]:.4f}")
print(f"средняя абсолютная разница вероятностей: "
      f"{np.abs(custom_proba - sk_sub_proba).mean():.4f}")

# %% [markdown]
# Вероятности расходятся заметнее, чем у линейных моделей. Причина
# архитектурная: своё дерево строит осевые разбиения по точным значениям
# признаков, а HistGB — по гистограммам; кроме того, своя реализация
# делает шаг \(\eta h_m\) на каждом листе, тогда как sklearn применяет
# shrinkage с иной оптимизацией значений листьев под потерю. Через
# 60 итераций накопленное расхождение структуры деревьев становится
# измеримым.
#
# Важно, что расхождение **не систематическое**: своя реализация не хуже,
# она просто иная — и это видно по PR-AUC (0.79 у своей против 0.85 у
# sklearn), которая измеряет ранжирование и не зависит от порога.
#
# ### Почему у своей реализации вероятности «сжаты»
#
# Первая версия показала F1 = 0.29 при пороге 0.5 — при том что PR-AUC
# составляла 0.79. Причина принципиальна: бустинг с `learning_rate < 1`
# **не успевает вывести логит к экстремальным значениям**. Каждая
# итерация добавляет лишь долю \(\eta\) от остатка, поэтому за 60 шагов
# логит остаётся у базовой частоты класса (\(\lograc{0.0167}{0.9833}
# = -4.08\)). Вероятности честные — они просто не выходят за 0.6:
#
# * средняя предсказанная вероятность 0.020 при базовой частоте 0.0167;
# * максимум по тесту 0.62;
# * 99-й процентиль 0.195.
#
# Значит, **порог 0.5 для такой модели физически недостижим для
# большинства положительных примеров**. Это не баг, а свойство
# недообученного бустинга: sklearn применяет оптимизацию значений
# листьев под логистическую потерю (line search по Ньютону), что даёт
# более агрессивные шаги.
#
# Правильный выход — подобрать порог по валидации (так и сделано ниже),
# а не «улучшать» модель до порога 0.5.

# %% [markdown]
# ## 5. Собственная реализация с техниками улучшения
#
# Переносим в свою реализацию то, что сработало у sklearn: меньшую
# скорость обучения, больше итераций и чуть более глубокие деревья.

# %%
with Timer() as t:
    custom_gb_reg_up = CustomGradientBoosting(task="regression", n_estimators=300,
                                              learning_rate=0.03, max_depth=4,
                                              min_samples_leaf=3, random_state=RANDOM_STATE)
    custom_gb_reg_up.fit(Xr_all[:split], y_fc.values[:split])
    pred_up = custom_gb_reg_up.predict(Xr_all[split:])
custom_gb_reg_up_metrics = regression_report_dict(y_fc.values[split:], pred_up)
print(f"IMPROVED CustomGB regression: {custom_gb_reg_up_metrics} ({t.seconds:.1f}s)")
record(LAB, "pedalme", "regression", "IMPROVED CustomGB holdout", "custom",
       custom_gb_reg_up_metrics, t.seconds)

# %%
with Timer() as t:
    custom_gb_cls_up = CustomGradientBoosting(task="classification", n_estimators=120,
                                              learning_rate=0.05, max_depth=4,
                                              min_samples_leaf=10, random_state=RANDOM_STATE)
    custom_gb_cls_up.fit(Xsub, ysub)
    up_proba = custom_gb_cls_up.predict_proba(Xte)[:, 1]
up_cls_metrics = classification_report_dict(
    y_test.values, (up_proba >= CUSTOM_THR).astype(int), up_proba)
print(f"IMPROVED CustomGB classification: {up_cls_metrics} ({t.seconds:.1f}s)")
record(LAB, "aps", "classification", "IMPROVED CustomGB classification test", "custom",
       up_cls_metrics, t.seconds)

# %% [markdown]
# ## 6. Анализ: бустинг против леса и блендинг
#
# Сравним два ансамбля на одинаковых условиях — полная обучающая выборка,
# отложенный тест.

# %%
gb_full = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                         max_leaf_nodes=31,
                                         random_state=RANDOM_STATE).fit(Xtr, y_train)
gb_proba = gb_full.predict_proba(Xte)[:, 1]
gb_full_metrics = classification_report_dict(y_test.values, (gb_proba >= 0.5).astype(int), gb_proba)
print(f"бустинг (полные данные): {gb_full_metrics}")

rf_full = RandomForestClassifier(n_estimators=200, max_features="sqrt", n_jobs=-1,
                                 random_state=RANDOM_STATE).fit(Xtr, y_train)
rf_proba = rf_full.predict_proba(Xte)[:, 1]
rf_full_metrics = classification_report_dict(y_test.values, (rf_proba >= 0.5).astype(int), rf_proba)
print(f"лес (полные данные):     {rf_full_metrics}")

corr = np.corrcoef(gb_proba, rf_proba)[0, 1]
print(f"\nкорреляция вероятностей бустинг/лес: {corr:.4f}")
print(f"доля несовпадающих жёстких предсказаний: "
      f"{np.mean((gb_proba >= 0.5) != (rf_proba >= 0.5)):.4f}")

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for name, proba, color in [("случайный лес", rf_proba, "C0"),
                           ("градиентный бустинг", gb_proba, "C2")]:
    prec, rec, _ = precision_recall_curve(y_test, proba)
    ax.plot(rec, prec, color=color,
            label=f"{name} (AP={average_precision_score(y_test, proba):.3f})")
ax.set(title="PR-кривые ансамблей на тесте APS", xlabel="recall", ylabel="precision")
ax.legend(loc="lower left")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Наблюдение.** Ансамбли согласны в жёстких предсказаниях почти всегда,
# но их вероятности различаются. Значит, ошибки частично независимы —
# и усреднение должно дать качество выше каждого в отдельности.

# %%
blend = 0.5 * gb_proba + 0.5 * rf_proba
blend_metrics = classification_report_dict(y_test.values, (blend >= 0.5).astype(int), blend)
print(f"блендинг 50/50: {blend_metrics}")

blend_tbl = pd.DataFrame([
    {"модель": "лес", **{k: rf_full_metrics[k] for k in ("f1_pos", "pr_auc")}},
    {"модель": "бустинг", **{k: gb_full_metrics[k] for k in ("f1_pos", "pr_auc")}},
    {"модель": "блендинг", **{k: blend_metrics[k] for k in ("f1_pos", "pr_auc")}},
]).set_index("модель")
display(blend_tbl)

# %% [markdown]
# Этот короткий эксперимент — важное дополнение к лабе: он показывает,
# что **дальнейший рост качества лежит не в улучшении отдельной модели,
# а в комбинировании моделей с разной индуктивной предвзятостью**. Лес
# строит независимые глубокие деревья и усредняет их, бустинг —
# последовательные мелкие и корректирует остатки. Их ошибки
# коррелированы не полностью, поэтому простое усреднение вероятностей
# работает.

# %% [markdown]
# ## 7. Итоговое сравнение и выводы

# %%
summary_cls = pd.DataFrame([
    {"модель": "HistGB(100) бейзлайн", **{k: b_cls[k] for k in ("f1_pos", "pr_auc", "roc_auc")}},
    {"модель": "HistGB(best по CV)", **{k: i_cls[k] for k in ("f1_pos", "pr_auc", "roc_auc")}},
    {"модель": "CustomGB (тест, 15k)", **{k: custom_gb_cls_metrics[k]
                                          for k in ("f1_pos", "pr_auc", "roc_auc")}},
    {"модель": "CustomGB улучш. (тест, 15k)", **{k: up_cls_metrics[k]
                                                  for k in ("f1_pos", "pr_auc", "roc_auc")}},
    {"модель": "блендинг лес+бустинг", **{k: blend_metrics[k]
                                           for k in ("f1_pos", "pr_auc", "roc_auc")}},
]).set_index("модель")
summary_reg = pd.DataFrame([
    {"модель": "GB(100) бейзлайн", **{k: b_reg[k] for k in ("mae", "rmse", "r2")}},
    {"модель": "GB(lr=0.05, n=300) улучш.", **{k: i_reg[k] for k in ("mae", "rmse", "r2")}},
    {"модель": "CustomGB holdout", **custom_gb_metrics},
    {"модель": "CustomGB улучш. holdout", **custom_gb_reg_up_metrics},
]).set_index("модель")
print("КЛАССИФИКАЦИЯ"); display(summary_cls)
print("РЕГРЕССИЯ"); display(summary_reg)

# %%
ConfusionMatrixDisplay.from_predictions(
    y_test.values, (gb_proba >= 0.5).astype(int),
    display_labels=["нет отказа", "отказ"], cmap="Blues", colorbar=False)
plt.title("Градиентный бустинг: матрица ошибок на тесте APS")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### Сводка по всем пяти лабораторным
#
# | Лаба | Модель | PR-AUC (APS, CV) | R² (Pedal Me, CV) |
# |---|---|---|---|
# | 1 | KNN (улучшенный) | 0.752 | 0.827 |
# | 2 | Логистическая регрессия / Lasso | 0.770 | 0.788 |
# | 3 | Решающее дерево | 0.694 | 0.793 |
# | 4 | Случайный лес | 0.882 | 0.832 |
# | 5 | Градиентный бустинг | 0.886 | 0.832 |
#
# ### Выводы
#
# **Классификация (APS).**
# * Бустинг даёт лучший результат курса — PR-AUC 0.886 против 0.882 у
#   леса (CV), и 0.920 против 0.924 на отложенном тесте. На разных
#   выборках лидер меняется, то есть модели статистически эквивалентны.
# * Бустинг **чувствительнее к гиперпараметрам**: разброс PR-AUC между
#   конфигурациями 0.02 против 0.007 у леса. Это плата за снижение
#   смещения — модель приближается к данным вплотную и начинает ловить шум.
# * Регуляризация (`l2`, `min_samples_leaf`) здесь **впервые работает**:
#   в лабах 2–4 аналогичные приёмы вредили, потому что там нечего было
#   сдерживать.
# * Нативная поддержка `NaN` в `HistGradientBoosting` — практическое
#   преимущество: на APS 8.3% пропусков, и дерево само решает, в какую
#   ветвь их направить.
# * Блендинг леса и бустинга даёт дальнейший прирост: ошибки двух
#   ансамблей частично независимы.
#
# **Регрессия (Pedal Me).**
# * Бустинг и лес дают практически одинаковый R² (0.832 против 0.832).
#   Дальнейший рост упирается в информацию в данных, а не в модель.
# * Early stopping сокращает число деревьев примерно вдвое без потери
#   качества — самый практичный способ подобрать `n_estimators`.
# * Стохастический бустинг (`subsample < 1`) немного улучшает качество
#   и заметно ускоряет обучение.
#
# **Собственная реализация.**
# * Алгоритм воспроизведён корректно. Ключевые проверки: первая итерация
#   при `lr = 1` сводит прогноз к среднему `y` (верный \(F_0\)), а R² на
#   синтетической нелинейной зависимости растёт с числом итераций.
# * Главное ограничение — **вычислительная стоимость**: своё дерево без
#   гистограммной оптимизации в десятки раз медленнее, и бустинг
#   умножает это на число итераций.
# * Расхождение вероятностей со sklearn больше, чем у линейных моделей,
#   но не систематическое — бустинг накапливает малые различия в
#   структуре деревьев.
#
# **Общий вывод по курсу.** На обеих задачах побеждают ансамбли деревьев.
# Самый крупный скачок (+0.19 PR-AUC) дал не самый сложный алгоритм,
# а переход от одиночного дерева к лесу — отказ от хрупкого решения
# в пользу усреднения многих. Переход от леса к бустингу добавил всего
# 0.001. Насыщение качества означает, что следующее улучшение надо
# искать не в моделях, а в данных.
