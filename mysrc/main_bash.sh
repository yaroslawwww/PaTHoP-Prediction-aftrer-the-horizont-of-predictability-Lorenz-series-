#!/bin/bash
# Список всех поддерживаемых

# Значения параметра для третьего аргумента
param_values=("0.0001" "0.1" "-0.1" "-0.01")
shares=(
  0.0 0.09 0.18 0.27 0.36 0.45
  0.54 0.63 0.72 0.81 0.90 0.99
)

experiment_name="share_experiment"

for share in "${shares[@]}"; do
    for param in "${param_values[@]}"; do
        sbatch -A proj_1716 ./bash $param 10 $share $experiment_name
    done
done
