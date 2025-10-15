#!/bin/bash

DEVIATIONS=("0.1"  "2" "10" "-0.1" "0.01" "-0.01" "0.0001" "3" "4" "5" "6" "7" "8" "9")
for deviation in "${DEVIATIONS[@]}"; do

    sbatch -A proj_1716 ./bash \
      "$deviation" \
      "10" \
      "0" \
      "centroids_diff" \
      "10000"
done


sbatch -A proj_1716 ./bash \
  "0" \
  "10" \
  "0" \
  "centroids_diff" \
  "10000"

