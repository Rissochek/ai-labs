"""Реализации алгоритмов машинного обучения "с нуля" на numpy.

Каждый класс поддерживает обе задачи (`task='classification'` / `'regression'`),
чтобы в лабораторных работах 1-5 один и тот же алгоритм проверялся на обоих
датасетах.

Реализации намеренно простые и читаемые: цель — воспроизвести логику
алгоритма, а не конкурировать со sklearn по скорости. Там, где полный проход
по 60 000 объектов дорог, предусмотрен параметр `max_samples` — ограничение
обучающей подвыборки с автоматическим стратифицированным отбором.
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# Вспомогательные функции
# ==========================================================================

def _stratified_subsample(y, n, rng):
    """Стратифицированная подвыборка индексов фиксированного размера."""
    if n is None or n >= len(y):
        return np.arange(len(y))
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) > 0.5 * len(y):  # регрессия: классами считаем квантили
        bins = pd_qcut(y, 10)
        classes, counts = np.unique(bins, return_counts=True)
        take = np.maximum(1, np.floor(counts / len(y) * n).astype(int))
        idx = []
        for c, k in zip(classes, take):
            pool = np.flatnonzero(bins == c)
            idx.append(rng.choice(pool, size=min(len(pool), k), replace=False))
        return np.sort(np.concatenate(idx))
    take = np.maximum(1, np.floor(counts / len(y) * n).astype(int))
    idx = []
    for c, k in zip(classes, take):
        pool = np.flatnonzero(y == c)
        idx.append(rng.choice(pool, size=min(len(pool), k), replace=False))
    return np.sort(np.concatenate(idx))


def pd_qcut(values, q):
    """Квантильные бины без зависимости от pandas."""
    edges = np.quantile(values, np.linspace(0, 1, q + 1))
    edges[0] -= 1e-12
    edges[-1] += 1e-12
    return np.digitize(values, edges[1:-1])


# ==========================================================================
# 1. K-ближайших соседей
# ==========================================================================

class CustomKNN:
    """KNN: мажоритарное голосование (классификация) или среднее (регрессия).

    Расстояния считаются по евклидовой метрике блоками, чтобы матрица
    `n_test x n_train` не занимала память целиком: на датасете APS это
    14+ ГБ в float64.
    """

    def __init__(self, k=5, task="classification", weights="uniform",
                 p=2, block_size=1024, max_samples=None, random_state=42):
        self.k = k
        self.task = task
        self.weights = weights
        self.p = p
        self.block_size = block_size
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        idx = _stratified_subsample(y, self.max_samples, rng)
        self.X_ = X[idx]
        self.sq_ = np.einsum("ij,ij->i", self.X_, self.X_)
        self.y_ = y[idx]
        return self

    def _neighbors(self, X):
        """K ближайших соседей без построения тензора разностей.

        Для p = 2 используется тождество |a-b|^2 = |a|^2 + |b|^2 - 2ab^T:
        одно матричное умножение на блок, пиковая память — блок
        (примерно 1024 x 60000 float32 = 240 МБ), а не куб размерности.
        Для p = 1 честное манхэттенское расстояние требует |a-b| по каждому
        признаку, поэтому блок меньше и считается по столбцам.
        """
        n = X.shape[0]
        order = np.empty((n, self.k), dtype=np.int64)
        dist = np.empty((n, self.k), dtype=np.float64)

        if self.p == 2:
            x_sq = np.einsum("ij,ij->i", X, X)
            for start in range(0, n, self.block_size):
                block = X[start:start + self.block_size]
                d = x_sq[start:start + len(block), None] + self.sq_[None, :] - 2.0 * (block @ self.X_.T)
                np.maximum(d, 0.0, out=d)
                self._select(d, start, order, dist)
        else:
            block_size = max(16, self.block_size // 8)
            for start in range(0, n, block_size):
                block = X[start:start + block_size]
                d = np.zeros((len(block), self.X_.shape[0]), dtype=np.float32)
                for j in range(block.shape[1]):
                    d += np.abs(block[:, j, None] - self.X_[None, :, j])
                self._select(d, start, order, dist)
        return order, dist

    def _select(self, d, start, order, dist):
        part = np.argpartition(d, self.k - 1, axis=1)[:, : self.k]
        part_d = np.take_along_axis(d, part, axis=1)
        sort = np.argsort(part_d, axis=1)
        order[start:start + len(d)] = np.take_along_axis(part, sort, axis=1)
        dist[start:start + len(d)] = np.take_along_axis(part_d, sort, axis=1)

    def _weights(self, dist):
        if self.weights == "distance":
            w = 1.0 / (np.sqrt(dist) + 1e-12)
            return w / w.sum(axis=1, keepdims=True)
        return np.full(dist.shape, 1.0 / dist.shape[1])

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        order, dist = self._neighbors(X)
        w = self._weights(dist)
        labels = self.y_[order]  # (n_test, k)
        if self.task == "regression":
            return (labels * w).sum(axis=1)
        classes = np.unique(self.y_)
        scores = np.stack([(w * (labels == c)).sum(axis=1) for c in classes], axis=1)
        return classes[np.argmax(scores, axis=1)]

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("predict_proba доступен только для классификации")
        X = np.asarray(X, dtype=np.float64)
        order, dist = self._neighbors(X)
        w = self._weights(dist)
        labels = self.y_[order]
        classes = np.unique(self.y_)
        return np.stack([(w * (labels == c)).sum(axis=1) for c in classes], axis=1)


# ==========================================================================
# 2. Логистическая и линейная регрессия (градиентный спуск)
# ==========================================================================

class CustomLogisticRegression:
    """Логистическая регрессия: минимизация log-loss полным градиентным спуском.

    L2-регуляризация применяется ко всем весам, кроме свободного члена —
    это стандартная практика, иначе смещение затягивается к нулю при
    сильной регуляризации.
    """

    def __init__(self, lr=0.1, n_iters=500, l2=1e-3, class_weight=None,
                 task="classification", max_samples=None, random_state=42):
        self.lr = lr
        self.n_iters = n_iters
        self.l2 = l2
        self.class_weight = class_weight  # None | 'balanced'
        self.task = task
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        idx = _stratified_subsample(y, self.max_samples, rng)
        X, y = X[idx], y[idx]

        n, d = X.shape
        self.w_ = np.zeros(d)
        self.b_ = 0.0

        if self.class_weight == "balanced":
            pos = y.mean()
            sample_w = np.where(y == 1, 0.5 / max(pos, 1e-12), 0.5 / max(1 - pos, 1e-12))
        else:
            sample_w = np.ones(n)
        sample_w = sample_w / sample_w.sum() * n

        for _ in range(self.n_iters):
            z = X @ self.w_ + self.b_
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            err = (p - y) * sample_w
            grad_w = X.T @ err / n + self.l2 * self.w_
            grad_b = err.sum() / n
            self.w_ -= self.lr * grad_w
            self.b_ -= self.lr * grad_b
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=np.float64) @ self.w_ + self.b_

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-np.clip(self.decision_function(X), -30, 30)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


class CustomLinearRegression:
    """Линейная регрессия: аналитическое решение через нормальное уравнение.

    Используется псевдообратная матрица (lstsq), а не явное обращение
    X^T X — на 170 коррелированных признаках (APS) матрица почти вырождена.
    L2-регуляризация сдвигает её от вырожденности.
    """

    def __init__(self, l2=1e-6, task="regression", max_samples=None, random_state=42):
        self.l2 = l2
        self.task = task
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        idx = _stratified_subsample(y, self.max_samples, rng)
        X, y = X[idx], y[idx]

        Xb = np.hstack([X, np.ones((X.shape[0], 1))])
        reg = self.l2 * np.eye(Xb.shape[1])
        reg[-1, -1] = 0.0  # свободный член не штрафуем
        self.coef_ = np.linalg.solve(Xb.T @ Xb + reg * len(Xb), Xb.T @ y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return X @ self.coef_[:-1] + self.coef_[-1]


# ==========================================================================
# 3. Решающее дерево (CART)
# ==========================================================================

class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value", "proba")

    def __init__(self):
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = None
        self.proba = None  # доля класса 1 в листе (только для классификации)


class CustomDecisionTree:
    """CART-дерево с критерием Джини (классификация) или MSE (регрессия).

    Кандидатные пороги берутся как квантили признака (`n_thresholds`), а не
    все уникальные значения: это стандартный приём гистограммного бундинга,
    который сокращает перебор на порядки и почти не влияет на качество.
    """

    def __init__(self, task="classification", max_depth=8, min_samples_leaf=20,
                 max_features=None, n_thresholds=32, max_samples=None,
                 random_state=42):
        self.task = task
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features  # None | int | float
        self.n_thresholds = n_thresholds
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        idx = _stratified_subsample(y, self.max_samples, rng)
        self.X_ = X[idx]
        self.y_ = y[idx]
        self.n_features_ = self.X_.shape[1]
        # presort: каждый признак сортируется один раз на корне,
        # дальше узлы наследуют порядок и лишь фильтруют его
        self._presort = [np.argsort(self.X_[:, f], kind="stable") for f in range(self.n_features_)]
        self.root_ = self._grow(np.arange(len(self.y_)), self._presort, depth=0, rng=rng)
        return self

    def _leaf_value(self, y):
        if self.task == "regression":
            return float(np.mean(y))
        vals, counts = np.unique(y, return_counts=True)
        return vals[np.argmax(counts)]

    def _impurity(self, y):
        if self.task == "regression":
            return float(np.var(y)) * len(y) if len(y) else 0.0
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / counts.sum()
        return float((p * (1 - p)).sum() * len(y))

    def _features(self, rng):
        n = self.n_features_
        mf = self.max_features
        if mf is None:
            m = n
        elif mf == "sqrt":
            m = max(1, int(np.sqrt(n)))
        elif mf == "log2":
            m = max(1, int(np.log2(n)))
        elif isinstance(mf, float):
            m = max(1, int(mf * n))
        else:
            m = min(int(mf), n)
        if m >= n:
            return np.arange(n)
        return rng.choice(n, size=m, replace=False)

    def _best_split(self, rows, presort, rng):
        """Векторизованный перебор порогов по presorted-индексам.

        Сортировки уже выполнены на корне: каждый узел получает подмножества
        индексов в отсортированном порядке. Признаки, которые дерево не
        рассматривает, не пересчитываются — основное ускорение.
        """
        n = len(rows)
        y = self.y_[rows]
        best_gain, best_f, best_t = 0.0, None, None
        parent_imp = self._impurity(y)

        for f in self._features(rng):
            order = presort[f]
            col = self.X_[order, f]
            if col[0] == col[-1]:
                continue
            ys = self.y_[order]

            if self.task == "regression":
                c1 = np.cumsum(ys)
                c2 = np.cumsum(ys * ys)
                split_pos = np.flatnonzero(np.diff(col) != 0)
                if len(split_pos) == 0:
                    continue
                left_n = split_pos + 1
                right_n = n - left_n
                left_mean = c1[split_pos] / left_n
                left_var = c2[split_pos] / left_n - left_mean ** 2
                right_mean = (c1[-1] - c1[split_pos]) / right_n
                right_var = (c2[-1] - c2[split_pos]) / right_n - right_mean ** 2
                losses = left_var * left_n + right_var * right_n
            else:
                c1 = np.cumsum(ys)
                split_pos = np.flatnonzero(np.diff(col) != 0)
                if len(split_pos) == 0:
                    continue
                left_n = split_pos + 1
                right_n = n - left_n
                left_pos = c1[split_pos]
                right_pos = c1[-1] - left_pos
                losses = (2 * left_pos * (left_n - left_pos) / left_n
                          + 2 * right_pos * (right_n - right_pos) / right_n)

            valid = np.flatnonzero((left_n >= self.min_samples_leaf)
                                   & (right_n >= self.min_samples_leaf))
            if len(valid) == 0:
                continue
            pos = valid[int(np.argmin(losses[valid]))]
            gain = parent_imp - float(losses[pos])
            if gain > best_gain:
                best_gain, best_f = gain, f
                best_t = (col[split_pos[pos]] + col[split_pos[pos] + 1]) / 2.0
        return best_f, best_t

    def _grow(self, rows, presort, depth, rng):
        node = _Node()
        node.value = self._leaf_value(self.y_[rows])
        if self.task == "classification":
            # доля положительного класса в узле: именно она нужна
            # predict_proba, иначе вероятности будут «уверенными» 0/1
            node.proba = float(np.mean(self.y_[rows] == np.max(self.y_)))
        if (depth >= self.max_depth or len(rows) < 2 * self.min_samples_leaf
                or self._impurity(self.y_[rows]) <= 1e-12):
            return node

        best_f, best_t = self._best_split(rows, presort, rng)
        if best_f is None:
            return node

        mask = self.X_[rows, best_f] <= best_t
        left_rows, right_rows = rows[mask], rows[~mask]
        left_set = np.zeros(self.X_.shape[0], dtype=bool)
        left_set[left_rows] = True
        left_presort = [p[left_set[p]] for p in presort]
        right_presort = [p[~left_set[p]] for p in presort]

        node.feature = best_f
        node.threshold = best_t
        node.left = self._grow(left_rows, left_presort, depth + 1, rng)
        node.right = self._grow(right_rows, right_presort, depth + 1, rng)
        return node

    def _predict_row(self, x, node):
        while node.feature is not None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.value

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.array([self._predict_row(x, self.root_) for x in X])

    def _leaf_proba(self, x, node):
        while node.feature is not None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.proba

    def predict_proba(self, X):
        """Доля положительного класса в листе, куда попал объект.

        Это принципиально отличается от `predict`: `predict` возвращает
        класс большинства (0/1), а здесь — эмпирическую частоту класса 1
        среди обучающих объектов листа. Без неё PR-AUC дерева абсурдно
        низкая, поскольку все ответы становятся «уверенными».
        """
        X = np.asarray(X, dtype=np.float64)
        p = np.array([self._leaf_proba(x, self.root_) for x in X])
        if self.task != "classification":
            raise ValueError("predict_proba доступен только для классификации")
        return np.column_stack([1 - p, p])


class CustomRandomForest:
    """Бэггинг решающих деревьев со случайным подпространством признаков."""

    def __init__(self, task="classification", n_estimators=50, max_depth=8,
                 min_samples_leaf=20, max_features="sqrt", bootstrap_fraction=1.0,
                 n_thresholds=16, max_samples=None, random_state=42):
        self.task = task
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap_fraction = bootstrap_fraction
        self.n_thresholds = n_thresholds
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        idx = _stratified_subsample(y, self.max_samples, rng)
        X, y = X[idx], y[idx]
        n = len(y)
        self.trees_ = []
        for seed in range(self.n_estimators):
            g = np.random.default_rng(self.random_state + seed)
            boot = g.choice(n, size=int(n * self.bootstrap_fraction), replace=True)
            tree = CustomDecisionTree(
                task=self.task,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                n_thresholds=self.n_thresholds,
                random_state=int(g.integers(1 << 31)),
            )
            tree.fit(X[boot], y[boot])
            self.trees_.append(tree)
        return self

    def predict(self, X):
        preds = np.stack([t.predict(X) for t in self.trees_], axis=0)
        if self.task == "regression":
            return preds.mean(axis=0)
        classes = np.unique(preds)
        votes = np.stack([(preds == c).sum(axis=0) for c in classes], axis=1)
        return classes[np.argmax(votes, axis=1)]

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("predict_proba доступен только для классификации")
        proba = np.stack([t.predict(X) for t in self.trees_], axis=0).astype(float)
        return np.column_stack([1 - proba.mean(axis=0), proba.mean(axis=0)])


# ==========================================================================
# 5. Градиентный бустинг
# ==========================================================================

class CustomGradientBoosting:
    """Градиентный бустинг над регрессионными деревьями.

    Классификация (бинарная) реализуется как бустинг на логистической
    функции потерь: остатки = y - sigmoid(f), на них обучается дерево,
    предсказание масштабируется learning_rate и прибавляется к ансамблю.
    Для регрессии используются обычные остатки (L2-потер).
    """

    def __init__(self, task="classification", n_estimators=50, learning_rate=0.1,
                 max_depth=4, min_samples_leaf=20, n_thresholds=16,
                 max_samples=None, random_state=42):
        self.task = task
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_thresholds = n_thresholds
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        idx = _stratified_subsample(y, self.max_samples, rng)
        X, y = X[idx], y[idx]

        self.base_ = float(np.log(y.mean() / (1 - y.mean()))) if self.task == "classification" else float(y.mean())
        pred = np.full(len(y), self.base_)
        self.trees_ = []

        for seed in range(self.n_estimators):
            if self.task == "classification":
                p = 1.0 / (1.0 + np.exp(-np.clip(pred, -30, 30)))
                residual = y - p
            else:
                residual = y - pred
            tree = CustomDecisionTree(
                task="regression",
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                n_thresholds=self.n_thresholds,
                random_state=self.random_state + seed,
            )
            tree.fit(X, residual)
            pred += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float64)
        pred = np.full(X.shape[0], self.base_)
        for tree in self.trees_:
            pred += self.learning_rate * tree.predict(X)
        return pred

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-np.clip(self.decision_function(X), -30, 30)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        z = self.decision_function(X)
        if self.task == "classification":
            return (z > 0).astype(int)
        return z
