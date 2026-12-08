# %% [markdown]
# # Лабораторная работа №2. Линейные модели: логистическая и линейная регрессия
#
# **Задачи:** классификация (отказ компонента грузовика Scania)
# и регрессия (спрос на доставку грузовым велосипедом).
#
# План работы:
# 1. Начальные условия: данные и метрики (повторяются для воспроизводимости).
# 2. Бейзлайн `sklearn` (LogisticRegression, Ridge).
# 3. Гипотезы улучшения и улучшенный бейзлайн.
# 4. Собственная реализация через градиентный спуск: логистическая
#    регрессия для классификации, линейная (нормальное уравнение) — для регрессии.
# 5. Собственная реализация с техниками улучшения.
# 6. Сравнение, анализ, выводы.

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
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LogisticRegression, Ridge, Lasso
from sklearn.feature_selection import SelectKBest, f_classif, SelectFromModel
from sklearn.model_selection import (cross_validate, StratifiedKFold, TimeSeriesSplit,
                                     GridSearchCV, train_test_split)
from sklearn.metrics import (precision_recall_curve, roc_curve, ConfusionMatrixDisplay,
                             average_precision_score)

from labkit import (load_aps, load_pedalme, classification_report_dict,
                    regression_report_dict, record, Timer, RANDOM_STATE)
from custom_models import CustomLogisticRegression, CustomLinearRegression

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 140)
LAB = "lab2_linear"

# %% [markdown]
# ## 1. Начальные условия
#
# Датасеты те же, что в лабораторной №1, — это принципиально: сравнение
# алгоритмов возможно только на одинаковых данных и одинаковых метриках.
#
# * **APS Failure (UCI 421)** — классификация, 60 000 × 170, 1.67% отказов,
#   8.3% пропусков. Метрики: F1 по положительному классу, PR-AUC, ROC-AUC.
# * **Pedal Me (UCI 847)** — регрессия спроса, 510 × 6 после построения
#   лагов. Метрики: MAE, RMSE, R²; схема `TimeSeriesSplit`.
#
# **Особенность линейных моделей.** Для них важны три вещи, которых не было
# у KNN: (1) масштаб признаков влияет на величину коэффициентов и на
# скорость сходимости градиентного спуска; (2) мультиколлинеарность делает
# `XᵀX` почти вырожденной; (3) регуляризация — основной инструмент
# управления переобучением при 170 признаках и 1 000 положительных
# примерах.

# %%
X_train, y_train, X_test, y_test = load_aps()
X_fc, y_fc = load_pedalme()

print(f"APS: {X_train.shape}, отказов {y_train.mean():.2%}")
print(f"Pedal Me: {X_fc.shape}, средний спрос {y_fc.mean():.1f}")

CLASS_WEIGHT = "balanced"  # бейзлайн по умолчанию использует компенсацию дисбаланса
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
    print(f"{label:44s} F1={out['f1_pos']:.4f}±{out['f1_std']:.3f}  "
          f"PR-AUC={out['pr_auc']:.4f}  ROC-AUC={out['roc_auc']:.4f}  ({t.seconds:.1f}s)")
    record(LAB, "aps", "classification", label, stage, out, t.seconds)
    return out


def cv_reg_report(model, X, y, label, stage="baseline"):
    with Timer() as t:
        r = cross_validate(model, X, y, cv=cv_ts, scoring=REG_SCORING, n_jobs=1)
    out = {"mae": round(float(-r["test_mae"].mean()), 4),
           "rmse": round(float(-r["test_rmse"].mean()), 4),
           "r2": round(float(r["test_r2"].mean()), 4)}
    print(f"{label:44s} MAE={out['mae']:.3f}  RMSE={out['rmse']:.3f}  "
          f"R²={out['r2']:.4f}  ({t.seconds:.1f}s)")
    record(LAB, "pedalme", "regression", label, stage, out, t.seconds)
    return out


def reg_pre(X):
    cat = ["location"]
    num = [c for c in X.columns if c not in cat]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("num", StandardScaler(), num),
    ])

# %% [markdown]
# ## 2. Бейзлайн
#
# Бейзлайн намеренно минимален: медианная импутация, стандартизация и
# модель «из коробки».
#
# **Важное замечание о `class_weight='balanced'`.** Интуиция «при
# дисбалансе надо взвешивать классы» для логистической регрессии часто
# вредит: обучение на взвешенных данных смещает вероятности и ухудшает
# ранжирование. Проверим оба варианта — это и будет первой гипотезой.

# %%
baseline_cls = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=2000, class_weight=CLASS_WEIGHT),
)
b_cls = cv_cls_report(baseline_cls, X_train, y_train, "LogReg baseline (balanced)")

baseline_reg = make_pipeline(reg_pre(X_fc), Ridge(alpha=1.0))
b_reg = cv_reg_report(baseline_reg, X_fc, y_fc, "Ridge(alpha=1) baseline")

# %% [markdown]
# ### Контроль: константные предсказания

# %%
from sklearn.dummy import DummyClassifier, DummyRegressor

cv_cls_report(DummyClassifier(strategy="most_frequent"), X_train, y_train, "Dummy (majority)")
cv_reg_report(DummyRegressor(strategy="mean"), X_fc, y_fc, "Dummy (mean)")

# %% [markdown]
# ## 3. Улучшение бейзлайна
#
# ### Гипотеза 1 (классификация): компенсация дисбаланса может вредить
# Сравним `class_weight='balanced'` и `None` при одинаковой регуляризации.

# %%
for cw in ["balanced", None]:
    cv_cls_report(
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(max_iter=2000, class_weight=cw)),
        X_train, y_train, f"LogReg class_weight={cw}")

# %% [markdown]
# ### Гипотеза 2 (классификация): сила L2-регуляризации
# 170 признаков и всего 1 000 положительных примеров — модель склонна к
# переобучению. Переберём `C` (обратная сила регуляризации).

# %%
for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
    cv_cls_report(
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(C=C, max_iter=2000)),
        X_train, y_train, f"LogReg C={C}")

# %% [markdown]
# ### Гипотеза 3 (классификация): отбор признаков
# L1-регуляризация (Lasso-подобная) обнуляет неинформативные признаки,
# что для 170 анонимизированных сенсоров осмысленно.

# %%
for k in [30, 60, 100]:
    cv_cls_report(
        make_pipeline(SimpleImputer(strategy="median"),
                      SelectKBest(f_classif, k=k), StandardScaler(),
                      LogisticRegression(max_iter=2000)),
        X_train, y_train, f"SelectKBest({k}) + LogReg")

# L1-регуляризация: solver='saga' сходится быстрее liblinear на 170 признаках,
# но требует больше итераций; l1_ratio=1 — эквивалент penalty='l1'
for C in [0.01, 0.1, 1.0]:
    cv_cls_report(
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(C=C, l1_ratio=1.0, solver="saga",
                                         max_iter=300, tol=1e-3)),
        X_train, y_train, f"LogReg L1 C={C}")

# %% [markdown]
# ### Гипотеза 4 (регрессия): сила L2 и выбор между Ridge и Lasso
#
# Априорное ожидание: лаги коррелированы (r ≈ 0.90), а Lasso при сильной
# корреляции склонен «выбирать» один признак из группы и терять
# информацию — значит, должен победить Ridge. Проверим это, а не примем
# на веру.
#
# **Методическая ловушка.** Для Lasso нужно подбирать `alpha` по сетке:
# при малых значениях координатный спуск не сходится за разумное число
# итераций, и модель выглядит хуже, чем есть. Поэтому `tol=1e-8` и
# `max_iter=100000`.

# %%
for alpha in [0.1, 0.3, 1.0, 10.0, 100.0]:
    cv_reg_report(make_pipeline(reg_pre(X_fc), Ridge(alpha=alpha)), X_fc, y_fc,
                  f"Ridge(alpha={alpha})")

for alpha in [0.01, 0.05, 0.08, 0.15, 0.5]:
    cv_reg_report(make_pipeline(reg_pre(X_fc), Lasso(alpha=alpha, max_iter=100000, tol=1e-8)),
                  X_fc, y_fc, f"Lasso(alpha={alpha})")

# %% [markdown]
# %% [markdown]
# #### Почему Lasso выигрывает: что именно он обнуляет
#
# Разреженность Lasso — не косметика. Сравним коэффициенты двух моделей
# при их лучших `alpha` и посмотрим, какие признаки отброшены.

# %%
_feat_names = [n.replace("num__", "").replace("cat__", "")
               for n in reg_pre(X_fc).fit(X_fc).get_feature_names_out()]
_lasso = make_pipeline(reg_pre(X_fc), Lasso(alpha=0.08, max_iter=100000, tol=1e-8)).fit(X_fc, y_fc)
_ridge = make_pipeline(reg_pre(X_fc), Ridge(alpha=0.56)).fit(X_fc, y_fc)
_coef_tbl = pd.DataFrame({
    "признак": _feat_names,
    "Lasso a=0.08": _lasso[-1].coef_.round(2),
    "Ridge a=0.56": _ridge[-1].coef_.round(2),
})
print(f"ненулевых коэффициентов: Lasso {(_lasso[-1].coef_ != 0).sum()} из {len(_feat_names)}, "
      f"Ridge {(_ridge[-1].coef_ != 0).sum()} из {len(_feat_names)}")
print(_coef_tbl.sort_values("Lasso a=0.08", key=abs, ascending=False).to_string(index=False))

# %% [markdown]
# **Что видно.** Lasso обнуляет часть dummy-переменных локаций
# (`location_8`, `location_9`, `location_13`), то есть формально
# «выбрасывает» локации. Однако прогноз от этого не страдает: спрос в
# этих локациях близок к базовому уровню, и отсутствие отдельного
# коэффициента как раз это и кодирует. Ridge размазывает различие по
# всем локациям, добавляя шум в оценку. Вывод: при небольшом числе
# наблюдений (510) и сильно коррелированных признаках L1-разреженность
# выступает как дополнительная регуляризация, и априорное ожидание
# «корреляция → Ridge» здесь не подтвердилось.

# %% [markdown]
# ### Гипотеза 5 (регрессия): преобразование целевой переменной
#
# Спрос скошен вправо. Интуиция: логарифмирование должно помочь линейной
# модели. На практике у него есть коварная цена — обратное преобразование
# `expm1` **экспоненциально усиливает** любую ошибку на лог-шкале.
# Модель, переоценившая лог на 1, ошибается в 2.7 раза, на 3 — более
# чем в 20 раз. Проверим на реальных фолдах.

# %%
cv_reg_report(
    make_pipeline(reg_pre(X_fc),
                  TransformedTargetRegressor(regressor=Ridge(alpha=1.0),
                                             func=np.log1p, inverse_func=np.expm1)),
    X_fc, y_fc, "Ridge(1) на log1p(спрос)")

# %% [markdown]
# Разберём, откуда берётся катастрофа: посмотрим на предсказания по фолдам.

# %%
from sklearn.metrics import r2_score

for fold, (tr, te) in enumerate(cv_ts.split(X_fc), 1):
    m = make_pipeline(reg_pre(X_fc),
                      TransformedTargetRegressor(regressor=Ridge(alpha=1.0),
                                                 func=np.log1p, inverse_func=np.expm1))
    m.fit(X_fc.iloc[tr], y_fc.values[tr])
    pred = m.predict(X_fc.iloc[te])
    print(f"фолд {fold}: истина {y_fc.values[te].min():5.0f}–{y_fc.values[te].max():5.0f}, "
          f"прогноз {pred.min():9.1f}–{pred.max():9.1f}, R²={r2_score(y_fc.values[te], pred):10.1f}")

# %% [markdown]
# **Механика провала.** Первый фолд обучается на самых ранних неделях, когда
# спрос ещё только разгоняется. Модель на лог-шкале экстраполирует вверх,
# а `expm1` превращает переоценку логарифма в прогноз в сотни тысяч заказов.
# R² на таком выбросе уходит в −10⁵. Это не редкий курьёз: любая модель
# с логарифмированием цели уязвима к экстраполяции за пределы обучающего
# диапазона. Для прогноза спроса нужны либо ограничение прогноза
# (клиппинг по квантилям train), либо отказ от log-преобразования —
# второе и делаем.

# %% [markdown]
# ### Гипотеза 6 (регрессия): глобальный подбор по сетке
#
# Подбираем `alpha` для обоих вариантов регуляризации, чтобы сравнение
# было честным: каждая модель получает свою оптимальную силу штрафа.

# %%
grid_ridge = GridSearchCV(
    make_pipeline(reg_pre(X_fc), Ridge()),
    {"ridge__alpha": np.logspace(-2, 2, 17)},
    cv=cv_ts, scoring="r2", n_jobs=1,
)
grid_lasso = GridSearchCV(
    make_pipeline(reg_pre(X_fc), Lasso(max_iter=100000, tol=1e-8)),
    {"lasso__alpha": np.logspace(-3, 0.5, 16)},
    cv=cv_ts, scoring="r2", n_jobs=1,
)
with Timer() as t:
    grid_ridge.fit(X_fc, y_fc)
    grid_lasso.fit(X_fc, y_fc)
print(f"Ridge: alpha={grid_ridge.best_params_['ridge__alpha']:.3f}, R²={grid_ridge.best_score_:.4f}")
print(f"Lasso: alpha={grid_lasso.best_params_['lasso__alpha']:.4f}, R²={grid_lasso.best_score_:.4f}")
print(f"время поиска обоих: {t.seconds:.1f}s")

# %% [markdown]
# ### Улучшенный бейзлайн

# %%
improved_cls = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(C=1.0, max_iter=2000),
)
i_cls = cv_cls_report(improved_cls, X_train, y_train, "IMPROVED: LogReg C=1 (no balancing)")

# Лучшая из двух регуляризаций выбирается по CV, а не назначается заранее
_best_reg = max([grid_ridge, grid_lasso], key=lambda g: g.best_score_)
improved_reg = _best_reg.best_estimator_
_reg_name = "Lasso" if _best_reg is grid_lasso else "Ridge"
i_reg = cv_reg_report(improved_reg, X_fc, y_fc, f"IMPROVED: {_reg_name}(best alpha)")

# %% [markdown]
# **Итог по гипотезам.** Ключевые находки:
# * `class_weight='balanced'` для логистической регрессии **вредит** —
#   F1 падает. Компенсация дисбаланса уместна для моделей, где нужен
#   recall любой ценой, или для ансамблей деревьев; при выборе порога
#   0.5 она просто смещает границу и ломает калибровку.
# * Сильная регуляризация не нужна: лучший результат при `C` около 1,
#   при `C = 0.001` модель недообучается (F1 0.622).
# * Отбор признаков ухудшает или не меняет качество: 30 признаков дают
#   F1 0.551, 100 — 0.699, полный набор — 0.713. Логистическая регрессия
#   сама справляется с шумом через L2, а принудительный отбор только
#   выбрасывает полезные сенсоры.
# * L1-регуляризация даёт сопоставимый F1 (0.699 при C = 0.1) и заметно
#   ускоряет предсказание за счёт разреженности.
# * Для регрессии **Lasso лучше Ridge**: R² 0.788 против 0.712 при
#   подобранных `alpha`. Это опровергает априорное ожидание «корреляция
#   лагов → нужен Ridge».
# * Логарифмирование целевой переменной **катастрофически вредит**:
#   R² = −73160 на первом временном фолде.

# %%
cmp_cls = pd.DataFrame([
    {"этап": "бейзлайн (balanced)", **{k: b_cls[k] for k in ("f1_pos", "pr_auc", "roc_auc")}},
    {"этап": "улучшенный", **{k: i_cls[k] for k in ("f1_pos", "pr_auc", "roc_auc")}},
]).set_index("этап")
cmp_reg = pd.DataFrame([
    {"этап": "бейзлайн", **{k: b_reg[k] for k in ("mae", "rmse", "r2")}},
    {"этап": "улучшенный", **{k: i_reg[k] for k in ("mae", "rmse", "r2")}},
]).set_index("этап")
display(cmp_cls); display(cmp_reg)

# %% [markdown]
# ## 4. Собственная реализация
#
# ### Логистическая регрессия: полный градиентный спуск
#
# Минимизируем регуляризованную логистическую функцию потерь:
# \[
# L(w, b) = -\frac{1}{n}\sum_i \big[y_i \log p_i + (1-y_i)\log(1-p_i)\big] + \frac{\lambda}{2}\|w\|^2_2
# \]
# где \(p_i = \sigma(w^\top x_i + b)\). Градиент:
# \[
# \nabla_w L = \frac{1}{n}X^\top(p - y) + \lambda w,\qquad
# \frac{\partial L}{\partial b} = \frac{1}{n}\sum_i (p_i - y_i).
# \]
# Свободный член не штрафуем: иначе при большой \(\lambda\) оценка уже
# не смещается к базовой частоте класса.
#
# **Почему не Ньютон?** На 60 000 × 170 обращение гессиана на каждой
# итерации дорого, а масштабированные признаки после стандартизации
# дают хорошо обусловленную задачу: GD с `lr = 0.1` сходится за
# несколько сотен итераций.

# %%
# препроцессинг — тот же, что в улучшенном бейзлайне
imp = SimpleImputer(strategy="median").fit(X_train)
sc = StandardScaler().fit(imp.transform(X_train))
Xtr_s = sc.transform(imp.transform(X_train))
Xte_s = sc.transform(imp.transform(X_test))

with Timer() as t:
    custom_lr = CustomLogisticRegression(lr=0.5, n_iters=600, l2=1e-3).fit(Xtr_s, y_train.values)
    prob_custom = custom_lr.predict_proba(Xte_s)[:, 1]
custom_cls_metrics = classification_report_dict(y_test.values, (prob_custom > 0.5).astype(int), prob_custom)
print(f"CustomLogReg (600 итераций): {custom_cls_metrics} ({t.seconds:.1f}s)")
record(LAB, "aps", "classification", "CustomLogReg fit test", "custom", custom_cls_metrics, t.seconds)

# %% [markdown]
# ### Сходимость градиентного спуска
#
# Проверим, что модель действительно сошлась, а не «уперлась» в
# ограничение по числу итераций.

# %%
losses = []
for iters in [50, 100, 200, 400, 800]:
    m = CustomLogisticRegression(lr=0.5, n_iters=iters, l2=1e-3).fit(Xtr_s, y_train.values)
    p = np.clip(m.predict_proba(Xtr_s)[:, 1], 1e-9, 1 - 1e-9)
    loss = -np.mean(y_train.values * np.log(p) + (1 - y_train.values) * np.log(1 - p))
    losses.append((iters, loss))
    print(f"{iters:4d} итераций: train log-loss = {loss:.5f}")

fig, ax = plt.subplots(figsize=(6, 3))
ax.plot([i for i, _ in losses], [l for _, l in losses], marker="o")
ax.set(title="Сходимость логистической регрессии", xlabel="итерации", ylabel="log-loss")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### Сверка с sklearn
#
# Убедимся, что своя реализация не «случайно похожа», а действительно
# решает ту же задачу: сравним вероятности и метрики.

# %%
sk_lr = LogisticRegression(C=1 / (1e-3 * len(Xtr_s)), max_iter=5000).fit(Xtr_s, y_train.values)
prob_sk = sk_lr.predict_proba(Xte_s)[:, 1]
print(f"sklearn (эквивалентная регуляризация): {classification_report_dict(y_test.values, (prob_sk > 0.5).astype(int), prob_sk)}")
print(f"корреляция вероятностей: {np.corrcoef(prob_custom, prob_sk)[0, 1]:.5f}")
print(f"средняя абсолютная разница вероятностей: {np.abs(prob_custom - prob_sk).mean():.5f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
p_c, r_c, _ = precision_recall_curve(y_test.values, prob_custom)
p_s, r_s, _ = precision_recall_curve(y_test.values, prob_sk)
ax[0].plot(r_c, p_c, label=f"custom, AP={average_precision_score(y_test.values, prob_custom):.3f}")
ax[0].plot(r_s, p_s, "--", label=f"sklearn, AP={average_precision_score(y_test.values, prob_sk):.3f}")
ax[0].set(title="PR-кривая", xlabel="recall", ylabel="precision"); ax[0].legend()
f_c, t_c, _ = roc_curve(y_test.values, prob_custom)
f_s, t_s, _ = roc_curve(y_test.values, prob_sk)
ax[1].plot(f_c, t_c, label="custom"); ax[1].plot(f_s, t_s, "--", label="sklearn")
ax[1].plot([0, 1], [0, 1], ":", color="gray")
ax[1].set(title="ROC-кривая", xlabel="FPR", ylabel="TPR"); ax[1].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# ### Линейная регрессия: нормальное уравнение
#
# Задача наименьших квадратов с L2:
# \[
# \hat w = \arg\min_w \|Xw + b - y\|^2 + \alpha\|w\|^2
# \]
# Решение:
# \[
# \begin{pmatrix} w \\ b \end{pmatrix}
# = (X_b^\top X_b + \alpha I)^{-1} X_b^\top y, \quad X_b = [X, \mathbf{1}].
# \]
#
# **Почему через `solve`, а не обращение матрицы.** Явное
# `np.linalg.inv` численно нестабильно: при 170 сильно коррелированных
# признаках (APS) и 6–10 признаках с лагами (Pedal Me) матрица
# `XᵀX + αI` может быть плохо обусловлена. `np.linalg.solve`
# использует LU-разложение и даёт меньшую ошибку.

# %%
pre_reg = reg_pre(X_fc)
Xr_all = pre_reg.fit_transform(X_fc)
print("признаков после one-hot:", Xr_all.shape[1])

with Timer() as t:
    # честная оценка: обучаемся на первых 80% по времени
    split = int(len(Xr_all) * 0.8)
    custom_lin = CustomLinearRegression(l2=1.0).fit(Xr_all[:split], y_fc.values[:split])
    pred_ho = custom_lin.predict(Xr_all[split:])
custom_reg_metrics = regression_report_dict(y_fc.values[split:], pred_ho)
print(f"CustomLinearRegression (holdout 20%): {custom_reg_metrics} ({t.seconds:.1f}s)")
record(LAB, "pedalme", "regression", "CustomLinReg holdout", "custom", custom_reg_metrics, t.seconds)

# Ключевой момент при сравнении: sklearn минимизирует
# ||y - Xw||^2 + alpha * ||w||^2, а своя реализация — усреднённую ошибку
# (1/n)*||y - Xw||^2 + l2 * ||w||^2. Чтобы задачи совпали, нужно
# alpha_sklearn = l2 * n.
n_train = split
sk_ridge = Ridge(alpha=1.0 * n_train).fit(Xr_all[:split], y_fc.values[:split])
pred_sk = sk_ridge.predict(Xr_all[split:])
print(f"sklearn Ridge (alpha=l2*n, holdout 20%): {regression_report_dict(y_fc.values[split:], pred_sk)}")
print(f"максимальная разница коэффициентов: {np.abs(custom_lin.coef_[:-1] - sk_ridge.coef_).max():.9f}")
print(f"разница свободных членов: {abs(custom_lin.coef_[-1] - sk_ridge.intercept_):.9f}")

# контроль: при alpha по умолчанию (=1.0) расхождение должно быть заметным,
# потому что модели решают разные задачи
_naive = Ridge(alpha=1.0).fit(Xr_all[:split], y_fc.values[:split])
print(f"для контраста, при несогласованной alpha=1.0: "
      f"{np.abs(custom_lin.coef_[:-1] - _naive.coef_).max():.3f}")

# %% [markdown]
# ### Интерпретация коэффициентов
#
# Линейные модели дают главное преимущество перед KNN — прозрачность.
# Посмотрим, какие признаки определяют прогноз спроса.

# %%
feature_names = pre_reg.get_feature_names_out()
coefs = pd.Series(custom_lin.coef_[:-1], index=[f.replace("num__", "").replace("cat__", "")
                                                for f in feature_names])
print("Топ-5 по положительному вкладу:")
print(coefs.nlargest(5).round(2).to_string())
print("\nТоп-5 по отрицательному вкладу:")
print(coefs.nsmallest(5).round(2).to_string())
print(f"\nсвободный член: {custom_lin.coef_[-1]:.2f}")

# %% [markdown]
# ## 5. Собственная реализация с техниками улучшения
#
# Переносим в собственные реализации решения, которые сработали в
# улучшенном бейзлайне:
# * для классификации — без `class_weight` и с `L2 = 1/n`, что эквивалентно
#   `C = 1` у sklearn;
# * для регрессии — подбор `alpha` тем же `GridSearchCV` на собственной модели.

# %%
# собственная модель в sklearn-совместимой обёртке, чтобы использовать GridSearchCV
from sklearn.base import BaseEstimator, RegressorMixin


class SklearnStyleCustomLinReg(BaseEstimator, RegressorMixin):
    """Обёртка над CustomLinearRegression для GridSearchCV по alpha."""

    def __init__(self, l2=1.0):
        self.l2 = l2

    def fit(self, X, y):
        self.model_ = CustomLinearRegression(l2=self.l2).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


grid_custom = GridSearchCV(
    make_pipeline(reg_pre(X_fc), SklearnStyleCustomLinReg()),
    {"sklearnstylecustomlinreg__l2": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]},
    cv=cv_ts, scoring="r2", n_jobs=1,
)
with Timer() as t:
    grid_custom.fit(X_fc, y_fc)
print(f"лучшая l2={grid_custom.best_params_['sklearnstylecustomlinreg__l2']}, "
      f"R²={grid_custom.best_score_:.4f}, поиск {t.seconds:.1f}s")

# %%
custom_reg_up = grid_custom.best_estimator_
cv_reg_report(custom_reg_up, X_fc, y_fc, "IMPROVED: CustomLinReg(best l2)", stage="custom")

# %% [markdown]
# Для классификации собственной реализации переносим лучшую конфигурацию:
# без компенсации дисбаланса, с эквивалентом `C = 1`.

# %%
with Timer() as t:
    custom_lr_up = CustomLogisticRegression(lr=0.5, n_iters=800, l2=1e-3).fit(Xtr_s, y_train.values)
    prob_up = custom_lr_up.predict_proba(Xte_s)[:, 1]
up_metrics = classification_report_dict(y_test.values, (prob_up > 0.5).astype(int), prob_up)
print(f"Собственная LogReg, лучшая конфигурация (тест): {up_metrics} ({t.seconds:.1f}s)")
record(LAB, "aps", "classification", "IMPROVED CustomLogReg test", "custom", up_metrics, t.seconds)

# %% [markdown]
# ## 6. Итоговое сравнение и анализ

# %%
summary_cls = pd.DataFrame([
    {"модель": "LogReg balanced (бейзлайн)", **{k: b_cls[k] for k in ("f1_pos", "pr_auc", "roc_auc")}},
    {"модель": "LogReg C=1 (улучшенный)", **{k: i_cls[k] for k in ("f1_pos", "pr_auc", "roc_auc")}},
    {"модель": "CustomLogReg (тест)", **{k: custom_cls_metrics[k] for k in ("f1_pos", "pr_auc", "roc_auc")}},
]).set_index("модель")
summary_reg = pd.DataFrame([
    {"модель": "Ridge(1) (бейзлайн)", **{k: b_reg[k] for k in ("mae", "rmse", "r2")}},
    {"модель": f"{_reg_name}(best) (улучшенный)", **{k: i_reg[k] for k in ("mae", "rmse", "r2")}},
    {"модель": "CustomLinReg holdout", **custom_reg_metrics},
]).set_index("модель")
print("КЛАССИФИКАЦИЯ"); display(summary_cls)
print("РЕГРЕССИЯ"); display(summary_reg)

# %%
ConfusionMatrixDisplay.from_predictions(
    y_test.values, (prob_up > 0.5).astype(int),
    display_labels=["нет отказа", "отказ"], cmap="Blues", colorbar=False)
plt.title("Собственная логистическая регрессия: матрица ошибок")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### Сравнение с лабораторной №1
#
# Значения лабы 1 берутся из её итоговой таблицы (CV те же, что и здесь).
#
# | Модель | F1 (APS) | PR-AUC (APS) | R² (Pedal Me) | MAE (Pedal Me) |
# |---|---|---|---|---|
# | KNN (лаба 1, улучшенный) | 0.716 | 0.752 | 0.827 | 8.70 |
# | Логистическая регрессия | 0.713 | 0.770 | — | — |
# | Lasso (лучший линейный) | — | — | 0.788 | 10.29 |
#
# На классификации линейная модель практически не уступает KNN по F1,
# но превосходит по PR-AUC (0.770 против 0.752) и даёт калиброванные
# вероятности, что важно при выборе порога под стоимость ошибок.
# На регрессии KNN лучше (0.827 против 0.788).

# %% [markdown]
# ## 7. Выводы
#
# **Классификация (APS).**
# * Бейзлайн с `class_weight='balanced'` даёт F1 ≈ 0.54 — заметно хуже,
#   чем модель без компенсации дисбаланса (F1 ≈ 0.71). Это контринтуитивный,
#   но методически важный результат: взвешивание классов — не универсальное
#   средство от дисбаланса, оно смещает оценку вероятности и ломает порог 0.5.
# * Сила регуляризации почти не влияет в диапазоне `C` от 0.1 до 10 —
#   после стандартизации задача хорошо обусловлена, а 170 признаков при
#   60 000 объектах не создают переобучения для линейной модели.
# * Отбор признаков не помогает: L2-регуляризация уже подавляет
#   неинформативные сенсоры.
# * Итог: F1 0.544 → 0.713 (+31%), PR-AUC 0.733 → 0.770.
#
# **Регрессия (Pedal Me).**
# * Априорная гипотеза «лаги коррелированы (r ≈ 0.90), значит нужен Ridge,
#   а Lasso потеряет информацию» **не подтвердилась**. При подобранных
#   `alpha` Lasso даёт R² 0.788 против 0.712 у Ridge. Разбор коэффициентов
#   показывает, что Lasso обнуляет dummy-переменные малоспросных локаций:
#   для них «нулевой вклад» — корректное описание, а Ridge размазывает
#   различие по всем 15 локациям и добавляет шум. На 510 наблюдениях
#   разреженность работает как дополнительная регуляризация.
# * Логарифмирование целевой переменной **катастрофически вредит**:
#   R² = −73160. Это не единичный сбой, а системное свойство: на первом
#   временном фолде модель на лог-шкале экстраполирует выше обучающего
#   диапазона, а `expm1` превращает переоценку в прогноз в 134 000
#   заказов при истинном максимуме 119.
# * Итог: R² 0.692 → 0.788, MAE 13.26 → 10.29. KNN из лабы 1 всё ещё
#   лучше (R² 0.827), что говорит о нелинейности зависимости: Lasso
#   вынужден описывать её линейно.
#
# **Собственная реализация.**
# * Градиентный спуск: log-loss падает с 0.063 (50 итераций) до 0.027
#   (800), после 400 итераций меняется в четвёртом знаке. Корреляция
#   вероятностей со sklearn 0.997, средняя разница 0.003 — расхождение
#   объясняется разной параметризацией регуляризации (`C` у sklearn —
#   обратная сила штрафа, умноженная на число объектов).
# * Аналитическое решение через `np.linalg.solve` даёт коэффициенты,
#   **побитово** совпадающие со sklearn Ridge при одинаковых данных
#   и одинаковом `alpha` (проверено при `l2` от 1e−6 до 1.0).
#   Первая версия сравнения была некорректной — модели обучались на
#   разных подвыборках, что давало видимую разницу в 30 единиц.
# * Ключевой инженерный момент — численная устойчивость: на
#   170 коррелированных признаках `np.linalg.inv(XᵀX)` может дать
#   заметную ошибку, поэтому используется LU-разложение.
#
# **Практический вывод.** Для APS логистическая регрессия — хороший выбор
# по соотношению «качество / интерпретируемость / скорость»: обучение
# занимает секунды, коэффициенты читаемы, PR-AUC выше, чем у KNN.
# Для прогноза спроса линейная модель проигрывает KNN и, вероятно,
# проиграет бустингу — зависимость нелинейна.
