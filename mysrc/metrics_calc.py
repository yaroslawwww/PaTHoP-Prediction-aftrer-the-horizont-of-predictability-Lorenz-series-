import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.neighbors import NearestNeighbors


# 1. Внутрикластерная сумма квадратов (WSS)
def compute_wss(X, labels):
    non_noise_mask = (labels != 0)
    X_clean = X[non_noise_mask]
    labels_clean = labels[non_noise_mask]

    if len(X_clean) == 0:
        return 0.0

    unique_labels = np.unique(labels_clean)
    wss = 0.0
    for label in unique_labels:
        cluster_points = X_clean[labels_clean == label]
        centroid = np.mean(cluster_points, axis=0)
        distances = cdist(cluster_points, [centroid], 'euclidean')
        wss += np.sum(distances ** 2)
    return wss


# 2. R^2
def compute_r2(X, labels):
    non_noise_mask = (labels != 0)
    X_clean = X[non_noise_mask]
    labels_clean = labels[non_noise_mask]

    if len(X_clean) == 0:
        return 0.0

    overall_mean = np.mean(X_clean, axis=0)
    distances_to_mean = cdist(X_clean, [overall_mean], 'euclidean')
    tss = np.sum(distances_to_mean ** 2)
    wss = compute_wss(X, labels)  # Уже учитывает фильтрацию

    if tss == 0:
        return 1.0
    else:
        return 1 - wss / tss


# 3. Silhouette Score
def compute_silhouette(X, labels):
    non_noise_mask = (labels != 0)
    X_clean = X[non_noise_mask]
    labels_clean = labels[non_noise_mask]

    n = len(X_clean)
    if n == 0:
        return 0.0

    unique_labels = np.unique(labels_clean)
    K = len(unique_labels)
    if K <= 1:
        return 0.0

    D = cdist(X_clean, X_clean, 'euclidean')
    silhouette_vals = np.zeros(n)
    for i in range(n):
        cluster_i = labels_clean[i]
        mask_same = labels_clean == cluster_i
        a_i = np.mean(D[i, mask_same]) if np.sum(mask_same) > 1 else 0
        b_vals = []
        for k in unique_labels:
            if k == cluster_i:
                continue
            mask_other = labels_clean == k
            dist = np.mean(D[i, mask_other])
            b_vals.append(dist)
        b_i = np.min(b_vals) if b_vals else 0
        s_i = (b_i - a_i) / max(a_i, b_i) if max(a_i, b_i) > 0 else 0
        silhouette_vals[i] = s_i
    return np.mean(silhouette_vals)


# 4. Calinski-Harabasz Index
def compute_calinski_harabasz(X, labels):
    non_noise_mask = (labels != 0)
    X_clean = X[non_noise_mask]
    labels_clean = labels[non_noise_mask]

    if len(X_clean) == 0:
        return 0.0

    unique_labels = np.unique(labels_clean)
    k = len(unique_labels)
    n_samples = len(X_clean)

    if k < 2:
        return 0.0

    overall_mean = np.mean(X_clean, axis=0)
    bss = 0.0
    for label in unique_labels:
        cluster_points = X_clean[labels_clean == label]
        n_cluster = len(cluster_points)
        centroid = np.mean(cluster_points, axis=0)
        distance = np.linalg.norm(centroid - overall_mean)
        bss += n_cluster * distance ** 2

    wss = compute_wss(X, labels)  # Уже учитывает фильтрацию
    if wss == 0:
        return float('inf')
    else:
        return (bss / (k - 1)) / (wss / (n_samples - k))


# 5. Xie-Beni Index
def compute_xie_beni(X, labels):
    non_noise_mask = (labels != 0)
    X_clean = X[non_noise_mask]
    labels_clean = labels[non_noise_mask]

    if len(X_clean) == 0:
        return np.inf

    unique_labels = np.unique(labels_clean)
    centroids = []
    SSW = 0.0
    for k in unique_labels:
        cluster_points = X_clean[labels_clean == k]
        centroid = np.mean(cluster_points, axis=0)
        centroids.append(centroid)
        SSW += np.sum(cdist(cluster_points, [centroid], 'sqeuclidean'))

    if len(centroids) < 2:
        return np.inf

    min_centroid_dist = np.min(pdist(centroids, 'euclidean'))
    n = len(X_clean)
    return SSW / (n * min_centroid_dist ** 2)


# 6. Dunn Index
def compute_dunn_index(X, labels):
    non_noise_mask = (labels != 0)
    X_clean = X[non_noise_mask]
    labels_clean = labels[non_noise_mask]

    if len(X_clean) == 0:
        return 0.0

    unique_labels = np.unique(labels_clean)
    k = len(unique_labels)
    if k < 2:
        return 0.0

    min_inter = float('inf')
    for i in range(k):
        for j in range(i + 1, k):
            cluster_i = X_clean[labels_clean == unique_labels[i]]
            cluster_j = X_clean[labels_clean == unique_labels[j]]
            dists = cdist(cluster_i, cluster_j, 'euclidean')
            min_d = np.min(dists)
            if min_d < min_inter:
                min_inter = min_d

    if min_inter == 0:
        return 0.0

    max_intra = 0
    for label in unique_labels:
        cluster_points = X_clean[labels_clean == label]
        if len(cluster_points) < 2:
            continue
        dists = pdist(cluster_points, 'euclidean')
        max_d = np.max(dists)
        if max_d > max_intra:
            max_intra = max_d

    if max_intra == 0:
        return float('inf')
    else:
        return min_inter / max_intra


# 7. Davies-Bouldin Index
def compute_davies_bouldin(X, labels):
    non_noise_mask = (labels != 0)
    X_clean = X[non_noise_mask]
    labels_clean = labels[non_noise_mask]

    if len(X_clean) == 0:
        return 0.0

    unique_labels = np.unique(labels_clean)
    K = len(unique_labels)
    if K <= 1:
        return 0.0

    centroids = []
    s_i = []
    for k in unique_labels:
        cluster_points = X_clean[labels_clean == k]
        centroid = np.mean(cluster_points, axis=0)
        centroids.append(centroid)
        dists = cdist(cluster_points, [centroid], 'euclidean')
        s_i.append(np.mean(dists))

    centroids = np.array(centroids)
    db = 0
    for i in range(K):
        r_ij = []
        for j in range(K):
            if i == j:
                continue
            d_ij = np.linalg.norm(centroids[i] - centroids[j])
            r_ij.append((s_i[i] + s_i[j]) / d_ij)
        db += np.max(r_ij)
    return db / K


# 8. SD Index
def compute_sd_index(X, labels, alpha=1.0):
    non_noise_mask = (labels != 0)
    X_clean = X[non_noise_mask]
    labels_clean = labels[non_noise_mask]

    if len(X_clean) == 0:
        return 0.0

    unique_labels = np.unique(labels_clean)
    K = len(unique_labels)
    n_samples, n_features = X_clean.shape

    if K == 0:
        return 0.0

    overall_var = np.var(X_clean, axis=0, ddof=1)
    scat = 0.0
    for label in unique_labels:
        cluster_points = X_clean[labels_clean == label]
        cluster_var = np.var(cluster_points, axis=0, ddof=1)
        scat += np.linalg.norm(cluster_var) / np.linalg.norm(overall_var)
    scat /= K

    centroids = []
    for label in unique_labels:
        centroids.append(np.mean(X_clean[labels_clean == label], axis=0))
    centroids = np.array(centroids)

    if K < 2:
        return alpha * scat

    D_max = np.max(pdist(centroids, 'euclidean'))
    D_min = np.min(pdist(centroids, 'euclidean'))
    dis = (D_max / D_min) * np.sum(pdist(centroids, 'euclidean')) if D_min > 0 else 0
    return alpha * scat + dis


# 9. S_Dbw Index
def compute_sdbw_index(X, labels, radius_scale=0.1):
    non_noise_mask = (labels != 0)
    X_clean = X[non_noise_mask]
    labels_clean = labels[non_noise_mask]

    if len(X_clean) == 0:
        return 0.0

    unique_labels = np.unique(labels_clean)
    K = len(unique_labels)
    if K <= 1:
        return 0.0

    centroids = []
    variances = []
    for label in unique_labels:
        cluster_points = X_clean[labels_clean == label]
        centroid = np.mean(cluster_points, axis=0)
        centroids.append(centroid)
        variances.append(np.var(cluster_points, axis=0, ddof=1))

    centroids = np.array(centroids)
    variances = np.array(variances)
    overall_var = np.var(X_clean, axis=0, ddof=1)
    scat = np.sum(np.linalg.norm(variances, axis=1)) / (K * np.linalg.norm(overall_var))

    std_dev = np.sqrt(np.mean(np.linalg.norm(variances, axis=1)))
    radius = radius_scale * std_dev
    dens_bw = 0.0
    for i in range(K):
        for j in range(i + 1, K):
            midpoint = (centroids[i] + centroids[j]) / 2
            dists = cdist(X_clean, [midpoint], 'euclidean').flatten()
            density_ij = np.sum(dists <= radius)
            density_i = np.sum(cdist(X_clean[labels_clean == unique_labels[i]], [centroids[i]], 'euclidean') <= radius)
            density_j = np.sum(cdist(X_clean[labels_clean == unique_labels[j]], [centroids[j]], 'euclidean') <= radius)
            density_clusters = density_i + density_j
            if density_clusters > 0:
                dens_bw += density_ij / density_clusters

    dens_bw = dens_bw * 2 / (K * (K - 1))
    return scat + dens_bw


# 10. CVNN2 Index
def compute_cvnn2_index(X, labels, k_neighbors=5):
    non_noise_mask = (labels != 0)
    X_clean = X[non_noise_mask]
    labels_clean = labels[non_noise_mask]

    n_clean = len(X_clean)
    if n_clean == 0 or n_clean < k_neighbors + 1:
        return 0.0

    knn = NearestNeighbors(n_neighbors=k_neighbors + 1).fit(X_clean)
    _, indices = knn.kneighbors(X_clean)
    neighbor_indices = indices[:, 1:]

    same_label_count = 0
    for i in range(n_clean):
        neighbor_labels = labels_clean[neighbor_indices[i]]
        same_label_count += np.sum(neighbor_labels == labels_clean[i])

    return 1 - same_label_count / (n_clean * k_neighbors)


# 11. Процент шума (без изменений)
def compute_noise_percentage(labels):
    return np.sum(labels == 0) / len(labels) * 100


# 12. Средний размер кластера (без изменений)
def compute_avg_cluster_size(X, labels):
    unique_labels = np.unique(labels)
    unique_labels = unique_labels[unique_labels != 0]  # Уже исключает шум
    if len(unique_labels) == 0:
        return 0
    cluster_sizes = [len(X[labels == i]) for i in unique_labels]
    return np.mean(cluster_sizes)


# Словарь метрик остается без изменений
METRIC_FUNCTIONS = {
    'wss': compute_wss,
    'r2': compute_r2,
    'silhouette': compute_silhouette,
    'calinski_harabasz': compute_calinski_harabasz,
    'xie_beni': compute_xie_beni,
    'dunn_index': compute_dunn_index,
    'davies_bouldin': compute_davies_bouldin,
    'sd_index': compute_sd_index,
    'sdbw_index': compute_sdbw_index,
    'cvnn2_index': compute_cvnn2_index,
    'noise_percentage': compute_noise_percentage,
    'avg_cluster_size': compute_avg_cluster_size
}


def compute_single_metric(X, labels, metric_name):
    if metric_name not in METRIC_FUNCTIONS:
        raise ValueError(f"Неизвестная метрика: {metric_name}")
    return METRIC_FUNCTIONS[metric_name](X, labels)