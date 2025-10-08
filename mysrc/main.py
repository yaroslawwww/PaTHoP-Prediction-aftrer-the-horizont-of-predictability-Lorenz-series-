# coding: utf-8
import sys
import numpy as np
import os
from WishartClusterizationAlgorithm import Wishart
from sklearn.cluster import DBSCAN
from scipy.spatial.distance import cdist
from scipy.stats import entropy
from tqdm import tqdm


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


class Templates:
    def __init__(self, template_length, max_template_spread):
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

    def get_z_vectors(self, time_series_list):
        all_train_sets = []
        for time_series in time_series_list:
            data = time_series.values
            if len(data) == 0: continue
            x_dim = self.templates.shape[0]
            y_dim = max(len(data) - self.templates[i][-1] for i in range(x_dim))
            if y_dim <= 0: continue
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

        if not all_train_sets:
            return np.empty((self.templates.shape[0], 0, self.templates.shape[1]))

        return np.concatenate(all_train_sets, axis=1)


class CentroidAnalyzer:
    def load_centroids_from_cache(self, time_series_list, template_length, max_template_spread, cache_path):
        templates = Templates(template_length, max_template_spread)
        motifs = dict()

        if not os.path.exists(cache_path):
            raise FileNotFoundError(f"Cache file not found: {cache_path}.")

        z_vectors = templates.get_z_vectors(time_series_list)
        save_labels = np.load(cache_path)

        for template in range(z_vectors.shape[0]):
            inf_mask = ~np.isinf(z_vectors[template]).any(axis=1)
            temp_z_v = z_vectors[template][inf_mask]

            if f"arr_{template}" not in save_labels: continue

            labels = save_labels[f"arr_{template}"]
            cluster_labels = np.unique(labels[labels > -1])

            current_motifs = [temp_z_v[labels == i].mean(axis=0) for i in cluster_labels]

            if current_motifs:
                motifs[template] = np.array(current_motifs)

        return motifs


def analyze_centroids(base_size_arg, added_size_arg, deviation_arg, template_length, max_template_spread):
    analyzer = CentroidAnalyzer()

    # --- CHANGED: Correctly reconstruct conditions for loading BOTH cache files ---
    # 1. Load BASE centroids (from 0_10000_0.0.npz)
    # This file was created with added_size=0, base_size=10000, deviation=0.0
    base_ts_ref = TimeSeries(size=10000, r=28)
    empty_ts_ref = TimeSeries(size=0, r=28)  # Represents the added_size=0 part
    base_cache_path = f"../assets/labels/0_10000_0.0.npz"

    print(f"Loading reference centroids from: {base_cache_path}")
    base_motifs = analyzer.load_centroids_from_cache(
        [base_ts_ref, empty_ts_ref],
        template_length, max_template_spread, base_cache_path
    )

    # 2. Load MIXED centroids (from the file specified by args)
    # This file was created with the sizes and deviation from the command line
    mixed_base_ts = TimeSeries(size=base_size_arg, r=28)
    mixed_added_ts = TimeSeries(size=added_size_arg, r=(28 + deviation_arg))
    mixed_cache_path = f"../assets/labels/{added_size_arg}_{base_size_arg}_{deviation_arg}.npz"

    print(f"Loading mixed centroids from: {mixed_cache_path}")
    mixed_motifs = analyzer.load_centroids_from_cache(
        [mixed_base_ts, mixed_added_ts],
        template_length, max_template_spread, mixed_cache_path
    )

    # 3. Compare and calculate metrics
    all_min_distances = []
    total_centroids = 0

    for template_idx, base_centroids in base_motifs.items():
        if template_idx in mixed_motifs:
            mixed_centroids = mixed_motifs[template_idx]
            distance_matrix = cdist(base_centroids, mixed_centroids)
            min_distances_for_template = np.min(distance_matrix, axis=1)
            all_min_distances.extend(min_distances_for_template)

    for _, centroids in mixed_motifs.items():
        total_centroids += len(centroids)

    avg_distance = np.mean(all_min_distances) if all_min_distances else np.nan
    avg_centroids_per_template = total_centroids / len(mixed_motifs) if mixed_motifs else 0.0

    return avg_distance, avg_centroids_per_template


def main():
    deviation = float(sys.argv[1])
    added_size = int(sys.argv[3])
    experiment = sys.argv[4]
    base_size = int(sys.argv[5])

    avg_distance, avg_centroids = analyze_centroids(
        base_size_arg=base_size,
        added_size_arg=added_size,
        deviation_arg=deviation,
        template_length=4,
        max_template_spread=10
    )

    output_dir = f"/home/ikvasilev/PaTHoP/assets/results/{experiment}"
    os.makedirs(output_dir, exist_ok=True)
    output_filename = f"{output_dir}/centroid_analysis.txt"

    with open(output_filename, "a") as f:
        f.write(f"{deviation},{base_size},{added_size},{avg_distance},{avg_centroids}\n")
    print(f"Results for deviation={deviation}, added_size={added_size} saved to {output_filename}")


if __name__ == '__main__':
    main()