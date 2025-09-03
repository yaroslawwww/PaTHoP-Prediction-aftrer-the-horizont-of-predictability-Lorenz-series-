import sys
import numpy as np
from sklearn.metrics import adjusted_rand_score
from tqdm import tqdm
from WishartClusterizationAlgorithm import Wishart
import os.path
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import psutil
from metrics_calc import *
class Lorentz:
    def __init__(self, s=10, b=8/3):
        self.s = s
        self.b = b
        self.r = None

    def X(self, x, y, s):
        return s * (y - x)

    def Y(self, x, y, z, r):
        return (-x) * z + r * x - y

    def Z(self, x, y, z, b):
        return x * y - b * z

    def RK4(self, x, y, z, s, r, b, dt):
        k1 = self.X(x, y, s)
        l1 = self.Y(x, y, z, r)
        m1 = self.Z(x, y, z, b)

        k2 = self.X(x + k1 * dt * 0.5, y + l1 * dt * 0.5, s)
        l2 = self.Y(x + k1 * dt * 0.5, y + l1 * dt * 0.5, z + m1 * dt * 0.5, r)
        m2 = self.Z(x + k1 * dt * 0.5, y + l1 * dt * 0.5, z + m1 * dt * 0.5, b)

        k3 = self.X(x + k2 * dt * 0.5, y + l2 * dt * 0.5, s)
        l3 = self.Y(x + k2 * dt * 0.5, y + l2 * dt * 0.5, z + m2 * dt * 0.5, r)
        m3 = self.Z(x + k2 * dt * 0.5, y + l2 * dt * 0.5, z + m2 * dt * 0.5, b)

        k4 = self.X(x + k3 * dt, y + l3 * dt, s)
        l4 = self.Y(x + k3 * dt, y + l3 * dt, z + m3 * dt, r)
        m4 = self.Z(x + k3 * dt, y + l3 * dt, z + m3 * dt, b)

        x += (k1 + 2*k2 + 2*k3 + k4) * dt / 6
        y += (l1 + 2*l2 + 2*l3 + l4) * dt / 6
        z += (m1 + 2*m2 + 2*m3 + m4) * dt / 6
        return x, y, z

    def generate(self, dt, steps, r=28):
        x0, y0, z0 = 1, 1, 1
        x_list, y_list, z_list = [x0], [y0], [z0]
        self.r = r
        for _ in range(steps):
            x, y, z = x_list[-1], y_list[-1], z_list[-1]
            x, y, z = self.RK4(x, y, z, self.s, self.r, self.b, dt)
            x_list.append(x)
            y_list.append(y)
            z_list.append(z)
        return np.array(x_list), np.array(y_list), np.array(z_list)

class TimeSeries:
    def __init__(self, series_type="Lorentz", size=0, r=28, dt=0.01, array=None):
        if series_type == "Lorentz":
            divisor = int(0.1 / dt)
            x, y, z = Lorentz().generate(dt=dt, steps=size * divisor, r=r)
            x = (x - x.min()) / (x.max() - x.min())
            self.values = list(x[::divisor])
        else:
            x = np.array(array)
            x = (x - x.min()) / (x.max() - x.min())
            self.values = list(x)
        self.train = None
        self.after_test_train = None
        self.test = None
        self.val = []
        self.time = list(range(len(self.values)))

    def split_train_val_test(self, window_index, test_size=100):
        if window_index + test_size > len(self.values):
            raise ValueError("Индекс теста выходит за диапазон")
        self.train = self.values[:window_index]
        self.test = self.values[window_index:window_index + test_size]

class Templates:
    def __init__(self, template_length, max_template_spread):
        self.train_set = None
        self.affiliation_matrix = None
        self.template_length = template_length
        self.max_template_spread = max_template_spread
        templates_quantity = max_template_spread ** (template_length - 1)
        templates = np.zeros((templates_quantity, template_length), dtype=int)
        for i in range(1, template_length):
            step_size = max_template_spread ** (template_length - i - 1)
            repeat_count = max_template_spread ** i
            block = np.repeat(np.arange(1, max_template_spread + 1), step_size)
            templates[:, i] = np.tile(block, repeat_count // max_template_spread) + templates[:, i - 1]
        self.templates = templates
        shapes = np.diff(templates, axis=1)
        self.observation_indexes = shapes[:, ::-1].cumsum(axis=1)[:, ::-1] * -1

    def add_data_to_train_set(self, data, all_train_sets):
        if len(data) == 0:
            return
        x_dim = self.templates.shape[0]
        y_dim = max(len(data) - self.templates[i][-1] for i in range(x_dim)) if x_dim > 0 else 0
        z_dim = self.templates.shape[1]
        if y_dim <= 0:
            return
        individual_train_set = np.full((x_dim, y_dim, z_dim), np.inf, dtype=float)
        for i in range(len(self.templates)):
            current_template = self.templates[i]
            template_window = current_template[-1]
            n_windows = len(data) - template_window
            if n_windows > 0:
                time_series_indexes = current_template + np.arange(n_windows)[:, None]
                time_series_vectors = data[time_series_indexes]
                individual_train_set[i, :n_windows] = time_series_vectors
        all_train_sets.append(individual_train_set)

    def add_data_to_affiliation_matrix(self, data, affiliation_matrix, index):
        x_dim = self.templates.shape[0]
        y_dim = max(len(data) - self.templates[i][-1] for i in range(x_dim)) if x_dim > 0 else 0
        z_dim = self.templates.shape[1]
        affiliation_matrix.append(np.full((x_dim, y_dim, z_dim), index, dtype=int))

    def create_train_set(self, time_series_list):
        all_train_sets = []
        affiliation_matrix = []
        for i, time_series in enumerate(time_series_list):
            data = np.array(time_series.train) if time_series.train is not None else np.array(time_series.values)
            if len(data) < 5:
                continue
            self.add_data_to_train_set(data, all_train_sets)
            self.add_data_to_affiliation_matrix(data, affiliation_matrix, i)
        if all_train_sets:
            self.train_set = np.concatenate(all_train_sets, axis=1)
            self.affiliation_matrix = np.concatenate(affiliation_matrix, axis=1)


class TSProcessor:
    def __init__(self, k=16, mu=0.45):
        self.ts_number = None
        self.templates_ = None
        self.time_series_ = None
        self.k, self.mu = k, mu
        self.motifs = None

    def fit(self, time_series_list, template_length, max_template_spread):
        print("Фиттинг\n")
        self.templates_ = Templates(template_length, max_template_spread)
        wishart = Wishart(k=self.k, mu=self.mu)
        self.motifs = dict()
        self.templates_.create_train_set(time_series_list)
        file_path = f"/home/yarik/Gromov/PaTHoP/assets/labels/clusters_diff.npz"
        self.labels_ = {}  # Для хранения меток кластеров по шаблонам
        self.affiliations_ = {}  # Для хранения принадлежности точек к исходным рядам
        if os.path.exists(file_path):
            save_labels = np.load(file_path)
            z_vectors = self.templates_.train_set
            for template in tqdm(range(z_vectors.shape[0])):
                inf_mask = ~np.isinf(z_vectors[template]).any(axis=1)
                temp_z_v = z_vectors[template][inf_mask]
                wishart.labels_ = save_labels[f"arr_{template}"]
                cluster_labels = np.unique(wishart.labels_[wishart.labels_ > 0])
                motifs = [temp_z_v[wishart.labels_ == i].mean(axis=0) for i in cluster_labels if i > 0]
                if template in self.motifs:
                    self.motifs[template] = np.vstack([self.motifs[template], np.array(motifs)])
                else:
                    self.motifs[template] = np.array(motifs) if motifs else np.array([])
            self.labels_[template] = wishart.labels_
            self.affiliations_[template] = self.templates_.affiliation_matrix[template][inf_mask]

        else:
            save_labels = []
            z_vectors = self.templates_.train_set
            for template in tqdm(range(z_vectors.shape[0])):
                inf_mask = ~np.isinf(z_vectors[template]).any(axis=1)
                temp_z_v = z_vectors[template][inf_mask]
                wishart.fit(temp_z_v)
                cluster_labels = np.unique(wishart.labels_[wishart.labels_ > 0])
                save_labels.append(wishart.labels_)
                motifs = [temp_z_v[wishart.labels_ == i].mean(axis=0) for i in cluster_labels if i > 0]
                if template in self.motifs:
                    self.motifs[template] = np.vstack([self.motifs[template], np.array(motifs)])
                else:
                    self.motifs[template] = np.array(motifs) if motifs else np.array([])
            self.labels_[template] = wishart.labels_
            self.affiliations_[template] = self.templates_.affiliation_matrix[template][inf_mask]


            if save_labels:
                np.savez(file_path, *save_labels)

        for template in self.motifs.keys():
            if self.motifs[template].size > 0:
                self.motifs[template] = np.array(self.motifs[template])




def main():
    # Параметры генерации временных рядов
    size = 5000
    dt = 0.001
    r_values = [28, 28.01, 28.001]

    # Генерация трех временных рядов
    time_series_list = []
    for r in r_values:
        ts = TimeSeries(series_type="Lorentz", size=size, r=r, dt=dt)
        time_series_list.append(ts)

    # Параметры кластеризации
    template_length = 4
    max_template_spread = 10
    k = 16
    mu = 0.45

    # Создаем два объединения: (ряд0, ряд1) и (ряд0, ряд2)
    combinations = [
        [time_series_list[0], time_series_list[1]],
        [time_series_list[0], time_series_list[2]]
    ]

    # Словари для хранения результатов кластеризации
    all_labels = {}

    for idx, comb in enumerate(combinations):
        print(f"Обработка комбинации {idx + 1}: r={[r_values[0], r_values[idx + 1]]}")

        # Инициализируем и обучаем процессор
        processor = TSProcessor(k=k, mu=mu)
        processor.fit(comb, template_length, max_template_spread)

        # Сохраняем метки кластеров для ряда0 в каждой комбинации
        labels_0 = {}
        for template_idx in processor.labels_:
            # Получаем метки для ряда0 (индекс 0 в комбинации)
            mask = processor.affiliations_[template_idx] == 0
            labels_0[template_idx] = processor.labels_[template_idx][mask]

        all_labels[f'comb_{idx}'] = labels_0

    # Сравниваем кластеризации для ряда0 из двух комбинаций
    ari_scores = []
    for template_idx in all_labels['comb_0']:
        if template_idx in all_labels['comb_1']:
            labels_0 = all_labels['comb_0'][template_idx]
            labels_1 = all_labels['comb_1'][template_idx]

            # Проверяем, что количество точек совпадает
            if len(labels_0) == len(labels_1):
                ari = adjusted_rand_score(labels_0, labels_1)
                ari_scores.append(ari)
            else:
                print(f"Шаблон {template_idx} имеет разное количество точек")

    # Вычисляем средний ARI по всем шаблонам
    mean_ari = np.mean(ari_scores)
    print(f"Средний ARI: {mean_ari:.4f}")
    print(f"Количество сравненных шаблонов: {len(ari_scores)}")


if __name__ == "__main__":
    main()
