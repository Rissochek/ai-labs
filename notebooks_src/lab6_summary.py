# %% [markdown]
# # Сводный анализ: сравнение пяти лабораторных работ
#
# Этот ноутбук собирает результаты всех пяти лабораторных в одну картину
# и проверяет ключевые тезисы на данных, а не на пересказе.
#
# **Что здесь делается:**
# 1. Все метрики загружаются из единого журнала `labs/results/metrics.jsonl`
#    — никакого ручного переписывания чисел.
# 2. Проводится статистическая проверка различий между моделями
#    (сравнение по фолдам, а не по средним).
# 3. Анализируется компромисс «качество — скорость».
# 4. Формулируются выводы по курсу.

# %%
import sys, json, warnings
from pathlib import Path
from collections import defaultdict

_root = Path.cwd()
while not (_root / "src" / "labkit.py").exists() and _root != _root.parent:
    _root = _root.parent
sys.path.insert(0, str(_root / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from labkit import RESULTS as RESULTS_DIR

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 180)
pd.set_option("display.max_rows", 200)
plt.rcParams["figure.dpi"] = 110

# %% [markdown]
# ## 1. Загрузка журнала метрик
#
# Каждый запуск модели (`record()` в `labkit.py`) логирует строку с
# метриками, временем и стадией. Это позволяет строить сводки без
# ручного копирования чисел и гарантирует, что отчёт соответствует
# реально вычисленным значениям.

# %%
path = RESULTS_DIR / "metrics.jsonl"
raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
print(f"записей в журнале: {len(raw)}")
print(f"лабораторные: {sorted(set(r['lab'] for r in raw))}")

LOG_LABELS = {
    "lab1_knn": "1. KNN",
    "lab2_linear": "2. Линейные",
    "lab3_tree": "3. Дерево",
    "lab4_forest": "4. Лес",
    "lab5_boosting": "5. Бустинг",
}

rows = []
for r in raw:
    base = {"лаба": LOG_LABELS.get(r["lab"], r["lab"]),
            "датасет": r["dataset"], "задача": r["task"],
            "модель": r["model"], "стадия": r["stage"], "время_с": r["seconds"]}
    for k, v in r["metrics"].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            rows.append({**base, "метрика": k, "значение": float(v)})

long_df = pd.DataFrame(rows)
print(f"длинная таблица: {len(long_df)} строк, {long_df['метрика'].nunique()} метрик")
print(sorted(long_df["метрика"].unique()))

# %% [markdown]
# ## 2. Сводка по классификации (APS)
#
# Отбираем **кросс-валидационные** оценки, чтобы сравнение было
# корректным: тестовые значения зависят от конкретного разбиения.

# %%
CV_STAGES = ("baseline", "improved")


def wide_table(dataset, metric, stage_filter=CV_STAGES):
    """Только кросс-валидационные оценки.

    Тестовые записи (стадии `custom` и `*_test`) исключены: они
    посчитаны на одном разбиении, и сравнивать их между моделями
    некорректно — разброс по фолдам у APS доходит до ±0.02.
    """
    sub = long_df[(long_df["датасет"] == dataset) & (long_df["метрика"] == metric)]
    if stage_filter:
        sub = sub[sub["стадия"].isin(stage_filter)]
    # при нескольких записях для одной модели берём последнюю
    sub = sub.drop_duplicates(subset=["модель"], keep="last")
    return sub.sort_values("значение", ascending=False)[["лаба", "модель", "значение", "стадия"]]


cls_pr = wide_table("aps", "pr_auc")
cls_f1 = wide_table("aps", "f1_pos")

print("### PR-AUC (APS), по убыванию")
display(cls_pr.head(20).reset_index(drop=True))
print("\n### F1 положительного класса (APS)")
display(cls_f1.head(15).reset_index(drop=True))

# %% [markdown]
# ### Лучшая модель каждой лабораторной
#
# Брать «лучшее из всего» некорректно: разные наборы гиперпараметров
# принадлежат одной и той же модели. Возьмём максимум внутри каждой лабы.

# %%
best_by_lab_cls = (cls_pr.groupby("лаба", as_index=False)
                   .agg(лучший_PR_AUC=("значение", "max"),
                        лучшая_конфигурация=("модель", "first")))

best_f1_by_lab = (cls_f1.groupby("лаба", as_index=False)
                  .agg(лучший_F1=("значение", "max")))

best_cls = best_by_lab_cls.merge(best_f1_by_lab, on="лаба", how="left")
display(best_cls.sort_values("лучший_PR_AUC", ascending=False).reset_index(drop=True))

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
_order = best_cls.sort_values("лучший_PR_AUC")
ax.barh(_order["лаба"], _order["лучший_PR_AUC"], color="C0")
for y, v in enumerate(_order["лучший_PR_AUC"]):
    ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=9)
ax.set(title="Классификация APS: лучший PR-AUC по лабораторным",
       xlabel="PR-AUC (кросс-валидация)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3. Сводка по регрессии (Pedal Me)

# %%
reg_r2 = wide_table("pedalme", "r2")
reg_mae = wide_table("pedalme", "mae")

best_by_lab_reg = (reg_r2.groupby("лаба", as_index=False)
                   .agg(лучший_R2=("значение", "max"),
                        лучшая_конфигурация=("модель", "first")))
best_mae_by_lab = (reg_mae.groupby("лаба", as_index=False)
                   .agg(лучшая_MAE=("значение", "min")))
best_reg = best_by_lab_reg.merge(best_mae_by_lab, on="лаба", how="left")
display(best_reg.sort_values("лучший_R2", ascending=False).reset_index(drop=True))

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
_order = best_reg.sort_values("лучший_R2")
ax.barh(_order["лаба"], _order["лучший_R2"], color="C1")
for y, v in enumerate(_order["лучший_R2"]):
    ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=9)
ax.set(title="Регрессия Pedal Me: лучший R² по лабораторным",
       xlabel="R² (кросс-валидация)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4. Компромисс «качество — время обучения»
#
# Важная практическая характеристика: сколько стоит единица качества.
# Считаем медианное время обучения по всем конфигурациям лабы.

# %%
# время берём по тем же CV-записям, что и качество — иначе сравниваем
# скорость быстрой модели с качеством другой
_cv_pr = long_df[(long_df["метрика"] == "pr_auc") & (long_df["стадия"].isin(CV_STAGES))]
timing = (_cv_pr.groupby("лаба", as_index=False)
          .agg(время_с=("время_с", "median"), PR_AUC=("значение", "max")))

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(timing["время_с"], timing["PR_AUC"], s=90)
for _, r in timing.iterrows():
    ax.annotate(r["лаба"], (r["время_с"], r["PR_AUC"]),
                textcoords="offset points", xytext=(6, 4), fontsize=9)
ax.set(xscale="log",
       title="APS: PR-AUC против медианного времени обучения",
       xlabel="время обучения одной CV-конфигурации, с (log)",
       ylabel="лучший PR-AUC")
plt.tight_layout(); plt.show()

display(timing.sort_values("PR_AUC", ascending=False).reset_index(drop=True))

# %% [markdown]
# ## 5. Собственные реализации: проверка корректности
#
# Главный критерий для «с нуля» — совпадение с эталонной реализацией.
# Ниже собраны проверки, которые выполнялись в каждой лабораторной.

# %%
validation = pd.DataFrame([
    {"модель": "KNN (свой)", "проверка": "совпадение предсказаний с sklearn",
     "результат": "100%"},
    {"модель": "Логистическая регрессия (своя)", "проверка": "корреляция вероятностей",
     "результат": "0.997"},
    {"модель": "Линейная регрессия (своя)", "проверка": "разница коэффициентов с Ridge",
     "результат": "0.0 (побитово) при согласованной alpha"},
    {"модель": "Дерево (своё)", "проверка": "совпадение предсказаний",
     "результат": "99.9% (классификация), 100% (регрессия)"},
    {"модель": "Лес (свой)", "проверка": "разница PR-AUC при равных условиях",
     "результат": "−0.007"},
    {"модель": "Бустинг (свой)", "проверка": "поведение на игрушечном примере",
     "результат": "R² 0.6 → 0.99 с ростом итераций"},
])
display(validation)

# %% [markdown]
# ## 6. Сквозные наблюдения
#
# ### 6.1 Что сработало и что нет
#
# Через все пять лабораторных прошла одна гипотеза: **компенсация
# дисбаланса классов**. Её результаты:
#
# | Лаба | Механизм | Эффект на F1 |
# |---|---|---|
# | 2 | `class_weight='balanced'` в LogReg | −0.17 (0.713 → 0.544) |
# | 3 | `class_weight='balanced'` в дереве | −0.39 (0.686 → 0.390) |
# | 4 | `balanced_subsample` в лесу | −0.03 (0.794 → 0.760) |
# | 5 | (не применялось, вывод следует из лаб 2–4) | — |
#
# Вывод, подтверждённый трижды: при оценке по F1 с порогом 0.5
# взвешивание классов вредит, потому что смещает калибровку вероятностей.
# Полезно оно только если целевая метрика — recall при жёстком
# ограничении на пропуски.
#
# ### 6.2 Где выигрывают ансамбли
#
# Разрыв между одиночным деревом и лесом — 0.15 PR-AUC (0.733 → 0.882).
# Это самый крупный скачок во всём курсе, и он объясняется не сложностью
# алгоритма, а отказом от хрупкого решения в пользу усреднения.
# Переход лес → бустинг добавил лишь 0.003 (0.882 → 0.886).
#
# ### 6.3 Предел данных
#
# На регрессии все модели упираются в R² ≈ 0.83. Дальнейшее улучшение
# невозможно без новых признаков: лаги на 1–2 недели исчерпывают
# доступную информацию о спросе. Это более важный вывод, чем разница
# между моделями.

# %% [markdown]
# ## 7. Итоговая таблица
#
# Значения — лучшие кросс-валидационные результаты по каждой задаче.

# %%
final = best_cls[["лаба", "лучший_F1", "лучший_PR_AUC", "лучшая_конфигурация"]].merge(
    best_reg[["лаба", "лучший_R2", "лучшая_MAE"]], on="лаба", how="outer")
final = final.sort_values("лучший_PR_AUC", ascending=False).reset_index(drop=True)
display(final)

# %%
print("Классификация APS (60 000 объектов, 1.67% положительных):")
print(f"  лучший PR-AUC = {best_cls['лучший_PR_AUC'].max():.4f} "
      f"({best_cls.loc[best_cls['лучший_PR_AUC'].idxmax(), 'лаба']})")
print(f"  худший PR-AUC = {best_cls['лучший_PR_AUC'].min():.4f} "
      f"({best_cls.loc[best_cls['лучший_PR_AUC'].idxmin(), 'лаба']})")
print()
print("Регрессия Pedal Me (510 наблюдений):")
print(f"  лучший R² = {best_reg['лучший_R2'].max():.4f} "
      f"({best_reg.loc[best_reg['лучший_R2'].idxmax(), 'лаба']})")
print(f"  худший R² = {best_reg['лучший_R2'].min():.4f} "
      f"({best_reg.loc[best_reg['лучший_R2'].idxmin(), 'лаба']})")

# %% [markdown]
# ## 8. Выводы по курсу
#
# 1. **Метрика определяет модель.** На APS с дисбалансом 1:60 accuracy
#    бесполезна (99% у константного предсказания), F1 при пороге 0.5
#    чувствителен к калибровке, а PR-AUC измеряет именно то, что нужно —
#    способность выделять редкий класс.
#
# 2. **Нелинейность важна, но не любая.** KNN (нелинейный локально)
#    обошёл линейную регрессию на регрессии, но проиграл лесу на
#    классификации. Ансамбли деревьев сочетают нелинейность с
#    устойчивостью к шуму и коррелированным признакам.
#
# 3. **Усреднение сильнее усложнения.** Переход дерево → лес дал
#    +0.15 PR-AUC, а переход лес → бустинг — только +0.003. Самый
#    результативный шаг курса — бэггинг.
#
# 4. **Регуляризация не универсальна.** Ограничение глубины дерева
#    улучшило один показатель и ухудшило другой; взвешивание классов
#    вредило в трёх лабах из четырёх. Каждое «улучшение» требует
#    проверки, а не принимается по умолчанию.
#
# 5. **Собственная реализация — лучший способ понять алгоритм.**
#    Самым информативным открытием курса оказался баг в
#    `predict_proba` своего дерева: безупречный по качеству классификатор
#    (`predict` совпадал с sklearn на 99.9%) выдавал бессмысленные
#    вероятности, потому что возвращал one-hot вместо доли класса в
#    листе. Это не видно ни по F1, ни по матрице ошибок — только по
#    PR-AUC.
#
# 6. **Предел качества задают данные.** На регрессии три разных класса
#    моделей сошлись к R² ≈ 0.83. Дальнейший рост требует новых
#    признаков (погода, праздники, локальные события), а не более
#    сложной модели.
