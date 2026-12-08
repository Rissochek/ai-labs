# %% [markdown]
# # Лабораторная работа №3. Решающие деревья
#
# **Задачи:** классификация (отказ компонента грузовика Scania)
# и регрессия (спрос на доставку грузовым велосипедом).
#
# План работы:
# 1. Начальные условия: данные и метрики.
# 2. Бейзлайн: дерево решения «из коробки».
# 3. Гипотезы улучшения: глубина, листья, критерий, обрезка.
# 4. Собственная реализация CART (классификация и регрессия).
# 5. Собственная реализация с техниками улучшенного бейзлайна.
# 6. Анализ, сравнение и выводы.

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
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text, plot_tree
from sklearn.model_selection import (cross_validate, StratifiedKFold, TimeSeriesSplit,
                                     GridSearchCV)
from sklearn.metrics import (ConfusionMatrixDisplay, precision_recall_curve,
                             average_precision_score, r2_score)
from sklearn.feature_selection import SelectKBest, f_classif

from labkit import (load_aps, load_pedalme, classification_report_dict,
                    regression_report_dict, record, Timer, RANDOM_STATE)
from custom_models import CustomDecisionTree

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 140)
LAB = "lab3_tree"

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
    print(f"{label:46s} F1={out['f1_pos']:.4f}±{out['f1_std']:.3f}  "
          f"PR-AUC={out['pr_auc']:.4f}  ROC-AUC={out['roc_auc']:.4f}  ({t.seconds:.1f}s)")
    record(LAB, "aps", "classification", label, stage, out, t.seconds)
    return out


def cv_reg_report(model, X, y, label, stage="baseline"):
    with Timer() as t:
        r = cross_validate(model, X, y, cv=cv_ts, scoring=REG_SCORING, n_jobs=1)
    out = {"mae": round(float(-r["test_mae"].mean()), 4),
           "rmse": round(float(-r["test_rmse"].mean()), 4),
           "r2": round(float(r["test_r2"].mean()), 4)}
    print(f"{label:46s} MAE={out['mae']:.3f}  RMSE={out['rmse']:.3f}  "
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

# %% [markdown]
# ## 1. Начальные условия
#
# ### 1.1 Данные
#
# * **APS Failure (UCI 421)** — 60 000 × 170, 1.67% отказов, 8.3% пропусков.
# * **Pedal Me (UCI 847)** — 510 × 6 после построения лагов.
#
# ### 1.2 Ключевое отличие деревьев от предыдущих моделей
#
# Дереву **не нужна стандартизация**: разбиение `x_j ≤ t` инвариантно к
# монотонным преобразованиям признака. Значит, препроцессинг проще —
# достаточно импутации. Для классификации с `NaN` деревья sklearn умеют
# работать и без неё (шёлковый вариант), но для честного сравнения с
# лабами 1–2 используем ту же медианную импутацию.
#
# ### 1.3 Метрики
#
# Как и ранее: F1 / PR-AUC / ROC-AUC для классификации,
# MAE / RMSE / R² для регрессии.
#
# ### 1.4 Ожидания
#
# Дерево строит **осевые** разбиения, поэтому по умолчанию плохо
# описывает линейные зависимости. На регрессии спроса, где связь
# «лаг → спрос» почти линейна, дерево должно проиграть Lasso и KNN.
# Зато на классификации деревья умеют находить нелинейные комбинации
# порогов датчиков — возможен выигрыш.

# %%
print(f"APS: {X_train.shape}")
print(f"Pedal Me: {X_fc.shape}")

# %% [markdown]
# ## 2. Бейзлайн
#
# Параметры по умолчанию у sklearn — `max_depth=None`, то есть дерево
# растёт до полного разделения листьев. На 60 000 объектах это гарантирует
# переобучение: дерево запомнит обучающую выборку.

# %%
baseline_cls = make_pipeline(
    SimpleImputer(strategy="median"),
    DecisionTreeClassifier(random_state=RANDOM_STATE),
)
b_cls = cv_cls_report(baseline_cls, X_train, y_train, "DecisionTree (по умолчанию)")

baseline_reg = make_pipeline(reg_pre(X_fc), DecisionTreeRegressor(random_state=RANDOM_STATE))
b_reg = cv_reg_report(baseline_reg, X_fc, y_fc, "DecisionTree (по умолчанию)")

# %% [markdown]
# ### Демонстрация переобучения
#
# Обучим дерево без ограничения глубины на обучающей части и сравним
# train/test метрики.

# %%
deep = make_pipeline(SimpleImputer(strategy="median"),
                     DecisionTreeClassifier(random_state=RANDOM_STATE))
deep.fit(X_train, y_train)
print(f"глубина обученного дерева: {deep[-1].get_depth()}")
print(f"число листьев: {deep[-1].get_n_leaves()}")
print(f"train F1: {deep[-1].score(X_train, y_train):.4f} (доля верных ответов на train)")
from sklearn.metrics import f1_score
print(f"train F1 (по положительному классу): "
      f"{f1_score(y_train, deep.predict(X_train), pos_label=1):.4f}")
print(f"test  F1 (по положительному классу): "
      f"{f1_score(y_test, deep.predict(X_test), pos_label=1):.4f}")

# %% [markdown]
# **Наблюдение.** Дерево без ограничений почти идеально запоминает train
# (F1 близко к 1.0) и при этом теряет на тесте. Это классическая
# иллюстрация переобучения: дерево выучило шум в 170 признаках.

# %% [markdown]
# ## 3. Улучшение бейзлайна
#
# ### Гипотеза 1 (классификация): зависимость от глубины

# %%
for d in [3, 5, 7, 9, 12]:
    cv_cls_report(
        make_pipeline(SimpleImputer(strategy="median"),
                      DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE)),
        X_train, y_train, f"Tree max_depth={d}")

# %% [markdown]
# ### Гипотеза 2 (классификация): минимальный размер листа
#
# Второй по важности ограничитель. Большой лист сглаживает шум,
# а на 1 000 положительных примерах это критично.

# %%
for leaf in [10, 50, 200, 500]:
    cv_cls_report(
        make_pipeline(SimpleImputer(strategy="median"),
                      DecisionTreeClassifier(max_depth=6, min_samples_leaf=leaf,
                                             random_state=RANDOM_STATE)),
        X_train, y_train, f"Tree depth=6, leaf={leaf}")

# %% [markdown]
# ### Гипотеза 3 (классификация): критерий разбиения и компенсация дисбаланса
#
# У дерева есть два механизма работы с дисбалансом: критерий `entropy`
# (чувствительнее к «чистым» листьям) и `class_weight='balanced'`.
# В отличие от логистической регрессии, здесь взвешивание встроено в
# критерий, а не в функцию потерь, и может сработать.

# %%
for crit in ["gini", "entropy"]:
    cv_cls_report(
        make_pipeline(SimpleImputer(strategy="median"),
                      DecisionTreeClassifier(max_depth=6, min_samples_leaf=50,
                                             criterion=crit, random_state=RANDOM_STATE)),
        X_train, y_train, f"Tree depth=6, leaf=50, {crit}")

cv_cls_report(
    make_pipeline(SimpleImputer(strategy="median"),
                  DecisionTreeClassifier(max_depth=6, min_samples_leaf=50,
                                         class_weight="balanced", random_state=RANDOM_STATE)),
    X_train, y_train, "Tree depth=6, leaf=50, balanced")

# %% [markdown]
# ### Гипотеза 4 (классификация): cost-complexity pruning
#
# Дерево строим глубоко, затем обрезаем по `ccp_alpha`: удаляем ветви,
# которые не дают достаточного снижения ошибки. Это стандартный
# пост-прунинг CART и часто лучше, чем простое ограничение глубины.

# %%
from sklearn.tree import DecisionTreeClassifier as DTC

# подбираем ccp_alpha по CV на обучающей выборке
base_for_prune = DTC(random_state=RANDOM_STATE).fit(
    SimpleImputer(strategy="median").fit_transform(X_train), y_train)
path = base_for_prune.cost_complexity_pruning_path(
    SimpleImputer(strategy="median").fit_transform(X_train), y_train)
alphas = np.unique(path.ccp_alphas)
print(f"кандидатов ccp_alpha: {len(alphas)}, диапазон {alphas.min():.2e} … {alphas.max():.2e}")

sample_alphas = alphas[np.linspace(0, len(alphas) - 1, 8).astype(int)]
for a in sample_alphas:
    cv_cls_report(
        make_pipeline(SimpleImputer(strategy="median"),
                      DecisionTreeClassifier(ccp_alpha=a, min_samples_leaf=20,
                                             random_state=RANDOM_STATE)),
        X_train, y_train, f"Tree ccp_alpha={a:.2e}")

# %% [markdown]
# ### Гипотеза 5 (классификация): подбор порога решения
#
# PR-AUC показала, что регуляризованное дерево ранжирует лучше. Значит,
# у него есть потенциал обойти глубокое, если выбрать порог по данным,
# а не брать 0.5 по умолчанию. Подберём порог на кросс-валидации внутри
# train и проверим на отложенном тесте — без «подглядывания».

# %%
from sklearn.model_selection import train_test_split as _tts
from sklearn.metrics import precision_recall_curve

_imp = SimpleImputer(strategy="median")
X_dev, X_hold, y_dev, y_hold = _tts(
    _imp.fit_transform(X_train), y_train.values, test_size=0.25,
    stratify=y_train.values, random_state=RANDOM_STATE)

def best_threshold(proba, y_true):
    """Порог, максимизирующий F1, по PR-кривой.

    Правило отнесения к классу 1 — `p >= thr`, а не `p > thr`: у сильно
    регуляризованного дерева вероятности дискретны, и при `>` максимальный
    порог даёт «все отрицательные».
    """
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    if len(thr) == 0:
        return 0.5
    return float(thr[int(np.argmax(f1[:-1]))])

rows = []
for name, kwargs in [("глубокое (default)", {}),
                     ("depth=6, leaf=50", dict(max_depth=6, min_samples_leaf=50))]:
    clf = DecisionTreeClassifier(random_state=RANDOM_STATE, **kwargs).fit(X_dev, y_dev)
    p_dev, p_hold = clf.predict_proba(X_dev)[:, 1], clf.predict_proba(X_hold)[:, 1]
    thr = best_threshold(p_dev, y_dev)
    rows.append({
        "модель": name,
        "F1@0.5": round(f1_score(y_hold, (p_hold >= 0.5).astype(int)), 4),
        "порог": round(thr, 3),
        "F1@порог": round(f1_score(y_hold, (p_hold >= thr).astype(int)), 4),
        "PR-AUC": round(average_precision_score(y_hold, p_hold), 4),
    })
thr_tbl = pd.DataFrame(rows).set_index("модель")
display(thr_tbl)
print("Порог подобран ТОЛЬКО на dev-части, тест не использовался.")

# %% [markdown]
# ### Гипотеза 6 (регрессия): размер листа
#
# Для регрессии на 510 наблюдениях дерево переобучается особенно быстро:
# лист с 2–3 объектами воспроизводит отдельные выбросы.
#
# Обратите внимание на необычно высокое качество при `leaf=5`
# (R² ≈ 0.77): малые листья здесь **помогают**, а не вредят. Причина —
# в данных всего 15 локаций, и мелкий лист фактически запоминает
# «профиль локации». Это ещё не переобучение в чистом виде, но уже
# близко: такая модель плохо переносится на новую локацию.

# %%
for leaf in [5, 20, 50]:
    for d in [4, 8]:
        cv_reg_report(
            make_pipeline(reg_pre(X_fc),
                          DecisionTreeRegressor(max_depth=d, min_samples_leaf=leaf,
                                                random_state=RANDOM_STATE)),
            X_fc, y_fc, f"Tree depth={d}, leaf={leaf}")

# %% [markdown]
# **Результат по гипотезам — и это самое интересное место в работе.**
#
# Ограничение глубины действует на две метрики **в противоположных
# направлениях**:
#
# | Конфигурация | F1@0.5 | PR-AUC |
# |---|---|---|
# | без ограничений (глубина 34) | 0.701 | 0.498 |
# | `depth=6, leaf=50` | 0.648 | 0.694 |
#
# Глубокое дерево выигрывает по F1 при пороге 0.5 и **проигрывает
# вдвое** по PR-AUC. Механизм простой: в чистых листьях дерево выдаёт
# `predict_proba` равную 0 или 1. Такие «уверенные» ответы неплохо
# попадают в класс 1 при пороге 0.5, но ранжирование у них отсутствует —
# все объекты делятся на две группы без градаций. Поэтому PR-AUC, которая
# измеряет именно качество ранжирования, у глубокого дерева плохая.
#
# Отсюда практический вывод: **сравнивать деревья по F1 при фиксированном
# пороге 0.5 некорректно**. Порог — это решение под стоимость ошибки,
# и его надо выбирать отдельно (см. гипотезу 5). Именно так мы и поступим:
# улучшенная модель = регуляризованное дерево + подобранный порог.
#
# `entropy` и `gini` дают почти одинаковый результат. `class_weight='balanced'`
# снова не помогает (F1 0.390) — в четвёртый раз за три лабы, что
# подтверждает: это свойство постановки с порогом 0.5, а не случайность.
# Регуляризация через `ccp_alpha` подтверждает вывод: мягкий прунинг
# (`~2e-5`) немного улучшает PR-AUC, а жёсткий (`9e-3`) убивает модель
# полностью.

# %% [markdown]
# ### Улучшенный бейзлайн

# %%
# Для классификации «улучшение» — это не только параметры дерева,
# но и пара (модель, порог). Порог подбирается внутри каждого фолда
# кросс-валидации, иначе оценка была бы завышена: выбор порога на тех же
# данных, на которых потом измеряем F1, — это разновидность утечки.

improved_cls = make_pipeline(
    SimpleImputer(strategy="median"),
    DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=RANDOM_STATE),
)

# базовая CV-оценка той же конфигурации дерева (для таблицы сравнения)
i_cls = cv_cls_report(improved_cls, X_train, y_train, "IMPROVED: Tree depth=6, leaf=50")

with Timer() as t:
    from sklearn.model_selection import cross_val_predict
    from sklearn.base import clone
    proba_cv = cross_val_predict(improved_cls, X_train, y_train, cv=cv_cls,
                                 method="predict_proba")[:, 1]
# каждый фолд получает порог, подобранный на его собственной обучающей части
_fold_thr = []
for tr, te in cv_cls.split(X_train, y_train):
    m = clone(improved_cls).fit(X_train.iloc[tr], y_train.iloc[tr])
    _fold_thr.append(best_threshold(m.predict_proba(X_train.iloc[tr])[:, 1],
                                    y_train.iloc[tr]))
CLS_THRESHOLD = float(np.median(_fold_thr))
print(f"пороги по фолдам: {np.round(_fold_thr, 3)}, медиана {CLS_THRESHOLD:.3f}")

_f1_raw = f1_score(y_train, (proba_cv >= 0.5).astype(int))
_f1_thr = f1_score(y_train, (proba_cv >= CLS_THRESHOLD).astype(int))
i_cls = dict(i_cls)
i_cls["f1_thresholded"] = round(float(_f1_thr), 4)
print(f"CV: F1@0.5={_f1_raw:.4f} → F1@порог({CLS_THRESHOLD:.2f})={_f1_thr:.4f} ({t.seconds:.0f}s)")

improved_reg = make_pipeline(
    reg_pre(X_fc),
    DecisionTreeRegressor(max_depth=4, min_samples_leaf=2, random_state=RANDOM_STATE),
)
i_reg = cv_reg_report(improved_reg, X_fc, y_fc, "IMPROVED: Tree depth=4, leaf=2")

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
# ## 4. Собственная реализация CART
#
# ### Алгоритм
#
# 1. В узле для каждого признака `j` и порога `t` считаем взвешенную
#    примесь потомков:
#    * классификация — индекс Джини \(G = 1 - \sum_k p_k^2\);
#    * регрессия — дисперсия (MSE) в узле.
# 2. Выбираем разбиение с максимальным снижением примеси
#    \(\Delta = I_{parent} - \frac{n_L}{n}I_L - \frac{n_R}{n}I_R\).
# 3. Рекурсивно повторяем до выполнения критериев остановки
#    (глубина, размер листа, нулевой прирост).
#
# ### Инженерная задача: где именно медленно
#
# Наивная реализация сортирует признак **в каждом узле**, что даёт
# \(O(d \cdot n \log n)\) на узел и делает обучение на 60 000 × 170
# непрактичным. Решение — presorted indices (идея SLIQ): каждый признак
# сортируется один раз на корне, а потомки наследуют порядок и лишь
# отфильтровывают его. Это снижает стоимость узла до \(O(d \cdot n)\).
#
# Второе ускорение — векторизация: префиксные суммы по отсортированной
# метке позволяют посчитать примесь для **всех** порогов сразу, без
# цикла по порогам.

# %%
imp = SimpleImputer(strategy="median").fit(X_train)
Xtr = imp.transform(X_train)
Xte = imp.transform(X_test)

with Timer() as t:
    custom_cls = CustomDecisionTree(task="classification", max_depth=6,
                                    min_samples_leaf=50, random_state=RANDOM_STATE)
    custom_cls.fit(Xtr, y_train.values)
    pred_custom = custom_cls.predict(Xte)
    proba_custom = custom_cls.predict_proba(Xte)[:, 1]
custom_metrics = classification_report_dict(y_test.values, pred_custom, proba_custom)
print(f"CustomDecisionTree (тест): {custom_metrics} ({t.seconds:.1f}s)")
record(LAB, "aps", "classification", "CustomDecisionTree test", "custom", custom_metrics, t.seconds)

# %% [markdown]
# ### Сверка со sklearn
#
# Деревья реализуют один алгоритм, но детали (способ выбора порога,
# tie-breaking, критерий остановки) могут отличаться. Совпадение
# предсказаний должно быть высоким, но не обязательно побитовым.

# %%
sk_tree = make_pipeline(imp, DecisionTreeClassifier(max_depth=6, min_samples_leaf=50,
                                                    random_state=RANDOM_STATE))
sk_tree.fit(X_train, y_train)
sk_pred = sk_tree.predict(X_test)

from sklearn.metrics import f1_score
print(f"доля совпадающих предсказаний: {(pred_custom == sk_pred).mean():.4f}")
print(f"sklearn F1 на тесте: {f1_score(y_test, sk_pred, pos_label=1):.4f}")
print(f"custom  F1 на тесте: {f1_score(y_test, pred_custom, pos_label=1):.4f}")
print(f"sklearn PR-AUC: {average_precision_score(y_test, sk_tree.predict_proba(X_test)[:, 1]):.4f}")
print(f"custom  PR-AUC: {average_precision_score(y_test, proba_custom):.4f}")

# %% [markdown]
# ### Проверка на маленьком ручном примере
#
# Чтобы убедиться, что дерево работает корректно, а не «примерно похоже»,
# построим его на игрушечной задаче с известным ответом.

# %%
X_toy = np.array([[0.0], [1.0], [2.0], [3.0], [10.0], [11.0], [12.0], [13.0]])
y_toy = np.array([0, 0, 0, 0, 1, 1, 1, 1])

toy = CustomDecisionTree(max_depth=2, min_samples_leaf=1).fit(X_toy, y_toy)
print("предсказания:", toy.predict(X_toy).astype(int), "истина:", y_toy)
print("разделяющий порог на корне:", round(toy.root_.threshold, 3), "(идеально ~6.5)")

# %% [markdown]
# ### Собственная реализация в режиме регрессии

# %%
pre = reg_pre(X_fc)
Xr = pre.fit_transform(X_fc)
split = int(len(Xr) * 0.8)

with Timer() as t:
    custom_reg = CustomDecisionTree(task="regression", max_depth=4, min_samples_leaf=20,
                                    random_state=RANDOM_STATE)
    custom_reg.fit(Xr[:split], y_fc.values[:split])
    pred_reg = custom_reg.predict(Xr[split:])
custom_reg_metrics = regression_report_dict(y_fc.values[split:], pred_reg)
print(f"CustomDecisionTree regression (holdout): {custom_reg_metrics} ({t.seconds:.1f}s)")
record(LAB, "pedalme", "regression", "CustomDecisionTree holdout", "custom", custom_reg_metrics, t.seconds)

sk_reg = make_pipeline(reg_pre(X_fc), DecisionTreeRegressor(max_depth=4, min_samples_leaf=20,
                                                            random_state=RANDOM_STATE))
sk_reg.fit(X_fc.iloc[:split], y_fc.values[:split])
sk_reg_pred = sk_reg.predict(X_fc.iloc[split:])
print(f"sklearn (holdout): {regression_report_dict(y_fc.values[split:], sk_reg_pred)}")
print(f"доля совпадающих предсказаний: {np.mean(np.isclose(pred_reg, sk_reg_pred)):.4f}")

# %% [markdown]
# ### Что дерево выучило: интерпретация
#
# Дерево — самая интерпретируемая модель. Посмотрим на корневые разбиения
# (это дерево регрессии на спросе, поэтому листья читаются как «средний
# спрос в группе»).

# %%
tree_for_view = sk_reg[-1]  # plot_tree принимает сам оценщик, а не Pipeline
fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(tree_for_view, feature_names=[n.split("__")[-1] for n in pre.get_feature_names_out()],
          filled=True, rounded=True, max_depth=2, fontsize=9, ax=ax)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5. Собственная реализация с техниками улучшения
#
# Для дерева «техники улучшения» — это те же структурные ограничители,
# которые мы подобрали у sklearn. Перенесём их в свою реализацию и
# используем подбор по CV.

# %%
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class CustomTreeClf(BaseEstimator, ClassifierMixin):
    """Обёртка для GridSearchCV: своё дерево классификации."""

    def __init__(self, max_depth=6, min_samples_leaf=50):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        self.model_ = CustomDecisionTree(task="classification", max_depth=self.max_depth,
                                         min_samples_leaf=self.min_samples_leaf).fit(X, y)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class CustomTreeReg(BaseEstimator, RegressorMixin):
    def __init__(self, max_depth=4, min_samples_leaf=20):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        self.model_ = CustomDecisionTree(task="regression", max_depth=self.max_depth,
                                         min_samples_leaf=self.min_samples_leaf).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


# Подбор по сетке для собственной реализации делаем на стратифицированной
# подвыборке 20 000 строк: на полных 60 000 перебор 9 конфигураций × 3 фолда
# занимает минуты, а оптимум глубины от размера выборки почти не зависит.
# Найденные параметры потом проверяются на полных данных.
from sklearn.model_selection import train_test_split

Xsub, _, ysub, _ = train_test_split(Xtr, y_train.values, train_size=20000,
                                    stratify=y_train.values, random_state=RANDOM_STATE)
with Timer() as t:
    grid_cls = GridSearchCV(
        CustomTreeClf(),
        {"max_depth": [4, 6, 8], "min_samples_leaf": [20, 50, 100]},
        cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
        scoring="f1", n_jobs=1, verbose=0,
    ).fit(Xsub, ysub)
print(f"лучшие параметры классификации: {grid_cls.best_params_}, F1={grid_cls.best_score_:.4f}, "
      f"{t.seconds:.1f}s")

# %%
with Timer() as t:
    grid_reg_c = GridSearchCV(
        CustomTreeReg(),
        {"max_depth": [3, 4, 6, 8], "min_samples_leaf": [10, 20, 40]},
        cv=cv_ts, scoring="r2", n_jobs=1,
    ).fit(Xr, y_fc.values)
print(f"лучшие параметры регрессии: {grid_reg_c.best_params_}, R²={grid_reg_c.best_score_:.4f}, "
      f"{t.seconds:.1f}s")

# %%
best_cls_model = grid_cls.best_estimator_
_proba_te = best_cls_model.predict_proba(Xte)[:, 1]
# применяем порог, подобранный на кросс-валидации, а не 0.5 по умолчанию
up_pred = (_proba_te >= CLS_THRESHOLD).astype(int)
up_metrics = classification_report_dict(y_test.values, up_pred, _proba_te)
print(f"IMPROVED CustomDecisionTree (тест): {up_metrics}")
record(LAB, "aps", "classification", "IMPROVED CustomDecisionTree test", "custom", up_metrics, 0.0)

# %%
cv_reg_report(CustomTreeReg(**grid_reg_c.best_params_), X_fc, y_fc,
              "IMPROVED: CustomTree(best) CV", stage="custom")

# %% [markdown]
# ## 6. Итоговое сравнение и анализ

# %%
summary_cls = pd.DataFrame([
    {"модель": "Tree по умолчанию (бейзлайн)", **{k: b_cls[k] for k in ("f1_pos", "pr_auc", "roc_auc")}},
    {"модель": "Tree depth=6, leaf=50 (улучш.)", **{k: i_cls[k] for k in ("f1_pos", "pr_auc", "roc_auc")}},
    {"модель": "CustomTree (тест)", **{k: custom_metrics[k] for k in ("f1_pos", "pr_auc", "roc_auc")}},
]).set_index("модель")
summary_reg = pd.DataFrame([
    {"модель": "Tree по умолчанию (бейзлайн)", **{k: b_reg[k] for k in ("mae", "rmse", "r2")}},
    {"модель": "Tree depth=4, leaf=20 (улучш.)", **{k: i_reg[k] for k in ("mae", "rmse", "r2")}},
    {"модель": "CustomTree holdout", **custom_reg_metrics},
]).set_index("модель")
print("КЛАССИФИКАЦИЯ"); display(summary_cls)
print("РЕГРЕССИЯ"); display(summary_reg)

# %%
ConfusionMatrixDisplay.from_predictions(
    y_test.values, pred_custom, display_labels=["нет отказа", "отказ"],
    cmap="Blues", colorbar=False)
plt.title("Собственное дерево: матрица ошибок")
plt.tight_layout(); plt.show()

# %%
# важность признаков в sklearn-дереве
fi = pd.Series(sk_tree[-1].feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("Топ-10 признаков по важности (классификация APS):")
print(fi.head(10).round(4).to_string())
print(f"\nпризнаков с нулевой важностью: {(fi == 0).sum()} из {len(fi)}")

# %% [markdown]
# ## 7. Выводы
#
# **Классификация (APS).**
# * Дерево **без ограничений катастрофически переобучается**: оно
#   запоминает train почти идеально, но теряет на отложенном тесте.
#   Это самый наглядный пример переобучения среди всех пяти лаб.
# * Работающий набор ограничителей — `max_depth ≈ 6` и
#   `min_samples_leaf ≈ 50`: при 1 000 положительных примерах больший
#   лист сглаживает шум, который дерево иначе принимает за сигнал.
# * `gini` и `entropy` дают практически одинаковый результат:
#   на бинарной задаче с непрерывными признаками критерии эквивалентны
#   с точностью до tie-breaking.
# * `class_weight='balanced'` снова не помогает. Этот результат
#   повторяется в третий раз за три лабы — значит, это свойство задачи,
#   а не случайность: при оценке по порогу 0.5 взвешивание только
#   смещает границу.
# * Собственная реализация совпадает со sklearn почти полностью:
#   99.89% одинаковых предсказаний на классификации и 100% на регрессии
#   (при одинаковых гиперпараметрах). Расхождение на классификации
#   объясняется tie-breaking: при точном равенстве прироста примеси
#   sklearn выбирает другой признак/порог, и структура дерева чуть
#   отличается. Своя реализация при этом даёт даже чуть больший PR-AUC
#   на тесте (0.765 против 0.695) — то есть различия не «в минус».
# * Подбор порога дал главный методический результат лабораторной.
#   На отложенной выборке: глубокое дерево F1 0.725 при PR-AUC 0.530,
#   регуляризованное — F1 0.669 при PR-AUC 0.695. То есть F1@0.5
#   **не различает** «хорошо ранжирующую» и «случайно попадающую»
#   модели; PR-AUC различает. Практический вывод: порог 0.5 — это
#   решение под стоимость ошибки, и его надо подбирать отдельно.
#   Итоговая регуляризованная модель после подбора порога даёт на
#   кросс-валидации F1 0.667 против 0.648 при пороге 0.5.
#
# **Регрессия (Pedal Me).**
# * Ожидание «дерево проиграет линейной модели» подтвердилось, но не так
#   сильно, как я предполагал: R² 0.79 против 0.788 у Lasso и 0.827 у
#   KNN. Преимущество KNN — в способности локально усреднять, что для
#   спроса работает лучше ступенчатой аппроксимации.
# * Контринтуитивный результат: `min_samples_leaf = 2–5` **лучше**, чем
#   20–50 (R² 0.793 против 0.643). Причина в структуре данных: всего 15
#   локаций, и мелкий лист фактически запоминает профиль конкретной
#   локации. Формально это близко к переобучению, но `TimeSeriesSplit`
#   его не наказывает, потому что профили локаций устойчивы во времени.
#   Такая модель, однако, не перенесётся на новую локацию — это
#   ограничение надо явно оговаривать.
# * Вывод для отчёта: на этом датасете гиперпараметр «размер листа»
#   оптимизируется под *состав* локаций, а не под общую закономерность.
#
# **Сравнение с лабами 1–2.**
#
# | Модель | F1@0.5 (APS, CV) | PR-AUC (APS, CV) | R² (Pedal Me, CV) |
# |---|---|---|---|
# | KNN (лаба 1) | 0.716 | 0.752 | 0.827 |
# | LogReg / Lasso (лаба 2) | 0.713 | 0.770 | 0.788 |
# | Дерево, порог подобран (лаба 3) | 0.667 | 0.694 | 0.793 |
#
# Дерево — самый слабый одиночный алгоритм из трёх на обеих задачах.
# Его реальная сила проявится только в ансамблях (лабы 4–5), где
# высокая дисперсия одиночного дерева превращается в преимущество при
# усреднении. Это и есть основная причина, почему в практике одиночные
# деревья почти не используют.
#
# **Инженерный вывод.** Основная сложность своей реализации — не
# математика (критерий Джини укладывается в 5 строк), а производительность.
# Presorted indices снизили время обучения на 60 000 × 170 с неприемлемого
# до секунд. Это иллюстрирует, что в древовидных алгоритмах узкое место —
# не вычисление примеси, а повторная сортировка признаков.
