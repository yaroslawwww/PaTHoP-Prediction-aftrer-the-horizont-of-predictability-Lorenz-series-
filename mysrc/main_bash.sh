#!/bin/bash
# Активация virtualenv от текущего пользователя (без sudo)
# Установка cpulimit при необходимости
if ! command -v cpulimit &> /dev/null; then
    echo "Установка cpulimit..."
    sudo apt update
    sudo apt install -y cpulimit
fi

# Определяем домашнюю директорию пользователя
if [ -n "$SUDO_USER" ]; then
    USER_HOME=$(eval echo ~$SUDO_USER)
else
    USER_HOME=$HOME
fi

# Активация virtualenv
source "$USER_HOME/myproject/venv/bin/activate"

# Проверка активации
if ! command -v python &> /dev/null; then
    echo "Ошибка: Python из virtualenv не доступен"
    exit 1
fi

# Полный список метрик
metrics=(
    'wss'
    'r2'
    'calinski_harabasz'
    'xie_beni'
    'davies_bouldin'
    'sd_index'
    'avg_cluster_size'
)

param_values=("0.001" "0.01" )

experiment_name="metrics_experiment"

# Полный путь к main.py
MAIN_PY_PATH="/home/yarik/Gromov/PaTHoP/mysrc/main.py"

for metric in "${metrics[@]}"; do
    for param in "${param_values[@]}"; do
        echo "======================================"
        echo "Запуск: $metric $param"
        echo "======================================"

        # Запускаем процесс в фоне
        python "$MAIN_PY_PATH" "$experiment_name" "$metric" "$param" &
        PID=$!

        # Даем процессу время на запуск
        sleep 1

        # Запускаем cpulimit для ограничения CPU
        cpulimit -l 90 -p $PID -b --include-children

        # Ждем завершения основного процесса
        wait $PID

        echo "Завершено: $metric $param"
        echo "--------------------------------------"
    done
done

echo "Все задачи завершены"