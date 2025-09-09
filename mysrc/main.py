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

    def fit(self, time_series_list, template_length, max_template_spread,idx):
        print("Фиттинг\n")
        self.templates_ = Templates(template_length, max_template_spread)
        wishart = Wishart(k=self.k, mu=self.mu)
        self.motifs = dict()
        self.templates_.create_train_set(time_series_list)
        file_path = f"/home/yarik/Gromov/PaTHoP/assets/labels/clusters_diff_{idx}.npz"
        # file_path = f"/home/ikvasilev/PaTHoP/assets/labels/clusters_diff_{idx}.npz"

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


def process_r_value(args):
    """
    Обрабатывает одно сравнение для конкретного значения r_i
    """
    r_i, base_ts, template_length, max_template_spread, k, mu, idx = args

    # Создаем временной ряд для текущего значения r
    compare_ts = TimeSeries(series_type="Lorentz", size=5000, r=r_i, dt=0.001)

    # Создаем комбинацию (базовый ряд, ряд для сравнения)
    comb = [base_ts, compare_ts]

    # Инициализируем и обучаем процессор
    processor = TSProcessor(k=k, mu=mu)
    processor.fit(comb, template_length, max_template_spread, idx)

    # Извлекаем метки для базового ряда
    labels_base = {}
    for template_idx in processor.labels_:
        mask = (processor.affiliations_[template_idx] == 0).all(axis=1)
        labels_base[template_idx] = processor.labels_[template_idx][mask]

    return r_i, labels_base

def main():
    # Параметры генерации временных рядов
    base_size = 5000  # Размер базового ряда
    dt = 0.001
    base_r = 28  # Базовое значение r

    # Генерируем 48 значений r от 28.0001 до 32
    r_values = np.linspace(28.0001, 32, 48)

    # Создаем базовый временной ряд (эталон)
    print("Создание базового временного ряда...")
    base_ts = TimeSeries(series_type="Lorentz", size=base_size, r=base_r, dt=dt)

    # Параметры кластеризации
    template_length = 4
    max_template_spread = 10
    k = 16
    mu = 0.45

    # Выполняем эталонную кластеризацию для базового ряда
    print("Выполнение эталонной кластеризации для базового ряда...")
    base_processor = TSProcessor(k=k, mu=mu)
    base_processor.fit([base_ts], template_length, max_template_spread, -1)

    # Извлекаем эталонные метки для базового ряда
    base_labels = {}
    for template_idx in base_processor.labels_:
        mask = (base_processor.affiliations_[template_idx] == 0).all(axis=1)
        base_labels[template_idx] = base_processor.labels_[template_idx][mask]

    # Подготавливаем аргументы для параллельной обработки
    tasks = []
    for idx, r_i in enumerate(r_values):
        tasks.append((r_i, base_ts, template_length, max_template_spread, k, mu, idx))

    # Выполняем вычисления параллельно
    results = {}

    with ProcessPoolExecutor(max_workers=4) as executor:
        # Создаем задачи для выполнения
        futures = {executor.submit(process_r_value, task): task[0] for task in tasks}

        # Обрабатываем результаты по мере их готовности
        for future in tqdm(as_completed(futures), total=len(r_values), desc="Обработка значений r"):
            r_i, labels = future.result()
            results[r_i] = labels

    # Вычисляем ARI для каждого значения r
    ari_results = []

    for r_i, labels in results.items():
        ari_scores = []
        for template_idx in base_labels:
            if template_idx in labels and len(base_labels[template_idx]) == len(labels[template_idx]):
                ari = adjusted_rand_score(base_labels[template_idx], labels[template_idx])
                ari_scores.append(ari)

        if ari_scores:
            mean_ari = np.mean(ari_scores)
            ari_results.append((r_i, mean_ari))
            print(f"r={r_i:.6f}, ARI={mean_ari:.4f}")
        else:
            print(f"Для r={r_i:.6f} не удалось вычислить ARI")

    # Сохраняем результаты в файл
    output_file = "/home/yarik/Gromov/assets/results/clusters_diff/ari_results.txt"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, 'w') as f:
        f.write("r_value\tARI\n")
        for r_i, ari in ari_results:
            f.write(f"{r_i:.6f}\t{ari:.6f}\n")

    print(f"Результаты сохранены в {output_file}")


if __name__ == '__main__':
    main()