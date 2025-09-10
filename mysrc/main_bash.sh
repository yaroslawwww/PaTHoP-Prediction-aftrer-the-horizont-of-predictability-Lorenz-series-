#!/bin/bash

experiment_name="deviations"
size=5000
sbatch -A proj_1716 ./bash 0 10 0 "$experiment_name" 5000
# Начальное и конечное значения отклонения
start=-10
end=-0.0001
num_values=24

# Вычисление шага между значениями
step=$(awk "BEGIN {printf \"%.10f\", ($end - $start) / ($num_values - 1)}")

# Цикл по всем значениям отклонения
for i in $(seq 0 $((num_values-1))); do
    # Вычисление текущего значения отклонения
    deviation=$(awk "BEGIN {printf \"%.5f\", $start + $i * $step}")

    # Запуск задачи через sbatch
    sbatch -A proj_1716 ./bash "$deviation" 10 "$size" "$experiment_name" 5000
done

