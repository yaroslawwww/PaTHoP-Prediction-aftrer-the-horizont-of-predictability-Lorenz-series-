# coding: utf-8
import sys
import numpy as np
import os
from WishartClusterizationAlgorithm import Wishart
from sklearn.cluster import DBSCAN
from scipy.spatial.distance import cdist
from tqdm import tqdm


def rmse(y_true, y_pred):
    y_pred = np.array(y_pred)
    y_true = np.array(y_true)
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true_masked = y_true[mask]
    y_pred_masked = y_pred[mask]
    return np.sqrt(np.mean((y_true_masked - y_pred_masked) ** 2)) if len(y_true_masked) > 0 else np.nan


def mape(y_true, y_pred):
    y_pred = np.array(y_pred)
    y_true = np.array(y_true)
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true_masked = y_true[mask]
    y_pred_masked = y_pred[mask]
    if len(y_true_masked) == 0:
        return 0
    zero_mask = y_true_masked != 0
    if not np.any(zero_mask):
        return np.nan
    y_true_non_zero = y_true_masked[zero_mask]
    y_pred_non_zero = y_pred_masked[zero_mask]
    return np.mean(np.abs((y_true_non_zero - y_pred_non_zero) / y_true_non_zero))


class Lorentz:
    def __init__(self, s=10, b=8 / 3):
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
        k_1 = self.X(x, y, s)
        l_1 = self.Y(x, y, z, r)
        m_1 = self.Z(x, y, z, b)

        k_2 = self.X((x + k_1 * dt * 0.5), (y + l_1 * dt * 0.5), s)
        l_2 = self.Y((x + k_1 * dt * 0.5), (y + l_1 * dt * 0.5), (z + m_1 * dt * 0.5), r)
        m_2 = self.Z((x + k_1 * dt * 0.5), (y + l_1 * dt * 0.5), (z + m_1 * dt * 0.5), b)

        k_3 = self.X((x + k_2 * dt * 0.5), (y + l_2 * dt * 0.5), s)
        l_3 = self.Y((x + k_2 * dt * 0.5), (y + l_2 * dt * 0.5), (z + m_2 * dt * 0.5), r)
        m_3 = self.Z((x + k_2 * dt * 0.5), (y + l_2 * dt * 0.5), (z + m_2 * dt * 0.5), b)

        k_4 = self.X((x + k_3 * dt), (y + l_3 * dt), s)
        l_4 = self.Y((x + k_3 * dt), (y + l_3 * dt), (z + m_3 * dt), r)
        m_4 = self.Z((x + k_3 * dt), (y + l_3 * dt), (z + m_3 * dt), b)

        x += (k_1 + 2 * k_2 + 2 * k_3 + k_4) * dt * (1 / 6)
        y += (l_1 + 2 * l_2 + 2 * l_3 + l_4) * dt * (1 / 6)
        z += (m_1 + 2 * m_2 + 2 * m_3 + m_4) * dt * (1 / 6)
        return x, y, z

    def generate(self, dt, steps, r=28):
        x_0, y_0, z_0 = 1, 1, 1
        x_list, y_list, z_list = [x_0], [y_0], [z_0]
        self.r = r
        for _ in range(steps):
            x, y, z = self.RK4(x_list[-1], y_list[-1], z_list[-1], self.s, self.r, self.b, dt)
            x_list.append(x)
            y_list.append(y)
            z_list.append(z)
        return np.array(x_list), np.array(y_list), np.array(z_list)


class TimeSeries:
    def __init__(self, series_type="Lorentz", size=0, r=28, dt=0.01, array=None):
        if series_type == "Lorentz":
            divisor = int(0.1 / dt)
            x, _, _ = Lorentz().generate(dt=dt, steps=size * divisor, r=r)
            x = (x - x.min()) / (x.max() - x.min())
            self.values = x[::divisor]
        else:
            self.values = np.array(array)
            self.values = (self.values - self.values.min()) / (self.values.max() - self.values.min())
        self.train = None
        self.test = None

    def split_train_val_test(self, window_index, test_size=100):
        if window_index + test_size > len(self.values):
            raise ValueError("test index out of range")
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
        y_dim = max(len(data) - self.templates[i][-1] for i in range(x_dim))
        if y_dim <= 0:
            return
        z_dim = self.templates.shape[1]
        individual_train_set = np.full((x_dim, y_dim, z_dim), np.inf, dtype=float)
        for i in range(len(self.templates)):
            template_window = self.templates[i][-1]
            n_windows = len(data) - template_window
            if n_windows > 0:
                time_series_indexes = self.templates[i] + np.arange(n_windows)[:, None]
                time_series_vectors = data[time_series_indexes]
                individual_train_set[i, :n_windows] = time_series_vectors
        all_train_sets.append(individual_train_set)

    def add_data_to_affiliation_matrix(self, data, affiliation_matrix, index):
        x_dim = self.templates.shape[0]
        y_dim = max(len(data) - self.templates[i][-1] for i in range(x_dim))
        z_dim = self.templates.shape[1]
        affiliation_matrix.append(np.full((x_dim, y_dim, z_dim), index, dtype=int))

    def create_train_set(self, time_series_list):
        all_train_sets = []
        affiliation_matrix = []
        for i, time_series in enumerate(time_series_list):
            data = np.array(time_series.train if time_series.train is not None else time_series.values)
            self.add_data_to_train_set(data, all_train_sets)
            self.add_data_to_affiliation_matrix(data, affiliation_matrix, i)
        if all_train_sets:
            self.train_set = np.concatenate(all_train_sets, axis=1)
            self.affiliation_matrix = np.concatenate(affiliation_matrix, axis=1)


class TSProcessor:
    def __init__(self, k=16, mu=0.45):
        self.templates_ = None
        self.time_series_ = None
        self.k, self.mu = k, mu
        self.motifs = None

    def fit(self, time_series_list, template_length, max_template_spread,file_path):
        print("fitting")
        self.templates_ = Templates(template_length, max_template_spread)
        self.templates_.create_train_set(time_series_list)
        wishart = Wishart(k=self.k, mu=self.mu)
        self.motifs = dict()
        save_labels = []
        z_vectors = self.templates_.train_set
        for template in tqdm(range(z_vectors.shape[0])):
            inf_mask = ~np.isinf(z_vectors[template]).any(axis=1)
            temp_z_v = z_vectors[template][inf_mask]
            wishart.fit(temp_z_v)
            cluster_labels, cluster_sizes = np.unique(wishart.labels_[wishart.labels_ > -1], return_counts=True)
            save_labels.append(wishart.labels_)
            motifs = [temp_z_v[wishart.labels_ == i].mean(axis=0) for i in cluster_labels]
            if template in self.motifs:
                self.motifs[template] += list(np.array(motifs).reshape(-1, len(motifs[0])))
            else:
                self.motifs[template] = list(np.array(motifs).reshape(-1, len(motifs[0])))
        np.savez(file_path, *save_labels)
        for template in self.motifs.keys():
            self.motifs[template] = np.array(self.motifs[template])


import numpy as np
from scipy.spatial.distance import cdist
from tqdm import tqdm
import multiprocessing as mp
from functools import partial


def process_combination(other_size):
    base_size = 10000
    base_series = TimeSeries(series_type="Lorentz", size=base_size, r=28)
    second_series = TimeSeries(series_type="Lorentz", size=other_size, r=28)
    base_processor = TSProcessor(k=16, mu=0.45)
    temp_path = f"../assets/labels/0_10000_0.0.npz"
    base_processor.fit(
        time_series_list=[base_series],
        template_length=4,
        max_template_spread=10,
        file_path=temp_path
    )
    other_processor = TSProcessor(k=16, mu=0.45)
    temp_path = f"../assets/labels/0_{other_size}_0.0.npz"
    other_processor.fit(
        time_series_list=[second_series],
        template_length=4,
        max_template_spread=10,
        file_path=temp_path
    )

    total_distance = 0
    total_pairs = 0

    for template_id in base_processor.motifs.keys():
        if template_id in other_processor.motifs:
            base_centroids = base_processor.motifs[template_id]
            other_centroids = other_processor.motifs[template_id]

            distances = cdist(base_centroids, other_centroids)

            min_distances = np.min(distances, axis=1)

            total_distance += np.sum(min_distances)
            total_pairs += len(min_distances)
    if total_pairs > 0:
        avg_distance = total_distance / total_pairs
        return avg_distance

def process_combination_added(other_size):
    base_size = 10000
    base_series = TimeSeries(series_type="Lorentz", size=base_size, r=28)
    second_series = TimeSeries(series_type="Lorentz", size=other_size, r=float(sys.argv[1])+28)
    base_processor = TSProcessor(k=16, mu=0.45)
    temp_path = f"../assets/labels/0_10000_0.0.npz"
    base_processor.fit(
        time_series_list=[base_series],
        template_length=4,
        max_template_spread=10,
        file_path=temp_path
    )
    other_processor = TSProcessor(k=16, mu=0.45)
    temp_path = f"../assets/labels/{other_size}_{10000}_{float(sys.argv[1])}.npz"
    other_processor.fit(
        time_series_list=[base_series,second_series],
        template_length=4,
        max_template_spread=10,
        file_path=temp_path
    )

    total_distance = 0
    total_pairs = 0
    avg_len_centroids = 0
    for template_id in base_processor.motifs.keys():
        if template_id in other_processor.motifs:
            base_centroids = base_processor.motifs[template_id]
            other_centroids = other_processor.motifs[template_id]

            distances = cdist(base_centroids, other_centroids)

            min_distances = np.min(distances, axis=1)

            total_distance += np.sum(min_distances)
            total_pairs += len(min_distances)
            avg_len_centroids += len(other_centroids)
    if total_pairs > 0:
        avg_distance = total_distance / total_pairs
        avg_len_centroids = avg_len_centroids / len(other_processor.motifs.keys())
        return avg_distance,avg_len_centroids


import multiprocessing as mp
from functools import partial


def main():
    sysargv5 = 10000
    sysargv3 = 0
    arg1 = float(sys.argv[1])

    with mp.Pool(processes=8) as pool:
        if arg1 == 0:
            sysargv5_list = [10000 + int((i * 30000) / 23) for i in range(1, 24)]
            process_func = partial(process_combination_wrapper, arg1=arg1, sysargv3=sysargv3)
            results = pool.map(process_func, sysargv5_list)

            with open(f"/home/ikvasilev/PaTHoP/assets/results/centroids_diff/x.txt", "a") as f:
                for result in results:
                    f.write(f"{result}\n")
            return

        else:
            sysargv3_list = [int((i * 30000) / 23) for i in range(1, 24)]
            process_func = partial(process_combination_added_wrapper, arg1=arg1, sysargv5=sysargv5)
            results = pool.map(process_func, sysargv3_list)

            with open(f"/home/ikvasilev/PaTHoP/assets/results/centroids_diff/x.txt", "a") as f:
                for result in results:
                    f.write(f"{result}\n")


def process_combination_wrapper(sysargv5, arg1, sysargv3):
    avg_distance, avg_len_centroids = process_combination(sysargv5)
    return f"{arg1} 0 {sysargv3} Size_experiment {sysargv5} {avg_distance} {avg_len_centroids}"


def process_combination_added_wrapper(sysargv3, arg1, sysargv5):
    avg_distance, avg_len_centroids = process_combination_added(sysargv3)
    return f"{arg1} 0 {sysargv3} centroids_diff {sysargv5} {avg_distance} {avg_len_centroids}"


if __name__ == "__main__":
    main()