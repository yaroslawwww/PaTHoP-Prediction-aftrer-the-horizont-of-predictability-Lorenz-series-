#!/bin/bash
# Список всех поддерживаемых метрик
metrics=(
    "wss"
    "r2"
    "calinski_harabasz"
    "xie_beni"
    "davies_bouldin"
    "noise_percentage"
    "avg_cluster_size"
)

# Значения параметра для третьего аргумента
param_values=("0.0001" "0.1" "-0.01" "-0.1" "10")

experiment_name="metrics_experiment"

for metric in "${metrics[@]}"; do
    for param in "${param_values[@]}"; do
        sbatch -A proj_1716 ./bash "$experiment_name" "$metric" "$param"
    done
done
