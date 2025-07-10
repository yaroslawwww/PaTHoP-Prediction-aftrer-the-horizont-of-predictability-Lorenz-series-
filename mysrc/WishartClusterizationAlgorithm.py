# coding: utf-8
import numpy as np
from collections import defaultdict
from math import gamma
from sklearn.neighbors import NearestNeighbors, BallTree


class Wishart:
    def __init__(self, k, mu):
        self.k, self.mu = k, mu
        self.labels_ = None
        self.clusters_centers_ = None
        self.center = None

    def significant(self, cluster_points, significances):
        if not cluster_points or len(cluster_points) == 0:
            return False
        sigs = [significances[i] for i in cluster_points]
        return max(sigs) - min(sigs) >= self.mu

    def fit(self, X):
        X = np.asarray(X)
        n = X.shape[0]
        dim = X.shape[1] if X.ndim > 1 else 1

        # Вычисление k-distance
        knn = NearestNeighbors(n_neighbors=self.k + 1)
        knn.fit(X)
        k_distances = knn.kneighbors(X, return_distance=True)[0][:, self.k]

        # Вычисление значимостей (ИСПРАВЛЕННАЯ СТРОКА)
        volumes = (np.pi ** (dim / 2) * k_distances ** dim) / gamma(dim / 2 + 1)
        significances = self.k / (np.maximum(volumes, 1e-9) * n)  # Добавлена закрывающая скобка

        # Инициализация структур данных
        labels = np.zeros(n, dtype=int)
        clusters = defaultdict(list)
        completed = defaultdict(bool)  # Автоматически False для новых ключей
        completed[0] = False  # Шум никогда не завершается
        next_label = 1
        processed = set()

        # BallTree для эффективного поиска соседей
        tree = BallTree(X)

        # Стабильная сортировка: при одинаковых расстояниях - по индексу
        order = np.lexsort((np.arange(len(k_distances)), k_distances))

        for i in order:
            processed.add(i)
            xi = X[i:i + 1]

            # Находим всех соседей в радиусе k-distance
            neighbors = tree.query_radius(xi, r=k_distances[i])[0]
            neighbors = [j for j in neighbors if j != i and j in processed]  # Только обработанные

            # Группируем соседей по кластерам (исключая шум)
            neighbor_labels = set()
            cluster_points_map = defaultdict(list)
            for j in neighbors:
                lbl = labels[j]
                if lbl != 0:  # Игнорируем шум при группировке
                    neighbor_labels.add(lbl)
                    cluster_points_map[lbl].append(j)

            # Проверка завершенных кластеров (только ненулевые)
            non_zero_labels = [lbl for lbl in neighbor_labels if lbl != 0]
            if non_zero_labels and all(completed[lbl] for lbl in non_zero_labels):
                labels[i] = 0
                clusters[0].append(i)
                continue

            # Активные кластеры (не завершенные и не шум)
            active_labels = [lbl for lbl in neighbor_labels if not completed[lbl]]

            # Создаем новый кластер если нет активных
            if not active_labels:
                new_label = next_label
                labels[i] = new_label
                clusters[new_label] = [i]
                completed[new_label] = False
                next_label += 1
                continue

            # Проверка значимости кластеров
            significant_labels = []
            for lbl in active_labels:
                if self.significant(clusters[lbl], significances):
                    significant_labels.append(lbl)

            # Обработка множества значимых кластеров
            if len(significant_labels) > 1:
                labels[i] = 0
                clusters[0].append(i)
                # Завершаем только значимые кластеры
                for lbl in significant_labels:
                    completed[lbl] = True
                continue

            # Выбор целевого кластера (предпочтение значимым)
            target = min(significant_labels) if significant_labels else min(active_labels)

            # Присоединение точки к кластеру
            labels[i] = target
            clusters[target].append(i)

            # Объединение кластеров
            for lbl in active_labels:
                if lbl != target:
                    # Перемещаем точки
                    for idx in clusters[lbl]:
                        labels[idx] = target
                        clusters[target].append(idx)
                    # Очищаем старый кластер
                    clusters[lbl] = []
                    completed[lbl] = True  # Помечаем как завершенный

        # Финализация результатов
        self.labels_ = labels
        self.center = X.mean(axis=0)
        self.clusters_centers_ = {}
        for lbl, points in clusters.items():
            if lbl != 0 and points:  # Игнорируем шум и пустые кластеры
                self.clusters_centers_[lbl] = X[points].mean(axis=0)

        return self