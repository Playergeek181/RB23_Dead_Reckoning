#!/bin/bash

set -eo pipefail

# ============================================================
# Processamento automático das ROS bags dos experimentos SBR
#
# Para cada bag:
# 1. Extrai /rb23/drive_status
# 2. Extrai /Robot/pose
# 3. Reconstrói o dead reckoning
# 4. Compara dead reckoning e OptiTrack
# ============================================================

EXPERIMENT_DIR="/home/denis/DENIS/RollerBot23/guardros_ws/experimentsSBR"
BAG_DIR="${EXPERIMENT_DIR}/rosbags"
SCRIPT_DIR="${EXPERIMENT_DIR}/scripts"

WHEEL_BASE="0.08"
GT_HEADING_OFFSET="3.141592653589793"

cd /home/denis/DENIS/RollerBot23/guardros_ws

source /opt/ros/humble/setup.bash
source install/setup.bash

cd "${EXPERIMENT_DIR}"

mkdir -p processed_data
mkdir -p figures

echo "============================================================"
echo "Iniciando processamento das ROS bags"
echo "============================================================"

processed_count=0
failed_count=0

for bag_path in "${BAG_DIR}"/*; do

    if [ ! -d "${bag_path}" ]; then
        continue
    fi

    bag_name="$(basename "${bag_path}")"

    # Ignora diretórios que não aparentam ser ROS bags.
    if [ ! -f "${bag_path}/metadata.yaml" ]; then
        echo "[IGNORADA] ${bag_name}: metadata.yaml não encontrado."
        continue
    fi

    echo
    echo "------------------------------------------------------------"
    echo "Processando: ${bag_name}"
    echo "------------------------------------------------------------"

    if (
        python3 "${SCRIPT_DIR}/extract_drive_status.py" \
            --bag "${bag_path}" \
            --output-prefix "${bag_name}"

        python3 "${SCRIPT_DIR}/extract_robot_pose.py" \
            --bag "${bag_path}" \
            --output-prefix "${bag_name}"

        python3 "${SCRIPT_DIR}/reconstruct_dead_reckoning.py" \
            --input "processed_data/${bag_name}_drive_status.csv" \
            --output-prefix "${bag_name}" \
            --wheel-base "${WHEEL_BASE}"

        python3 "${SCRIPT_DIR}/compare_trajectories.py" \
            --dead-reckoning \
                "processed_data/${bag_name}_dead_reckoning.csv" \
            --optitrack \
                "processed_data/${bag_name}_robot_pose.csv" \
            --output-prefix "${bag_name}" \
            --gt-heading-offset "${GT_HEADING_OFFSET}"
    ); then

        echo "[OK] ${bag_name}"
        processed_count=$((processed_count + 1))

    else

        echo "[ERRO] ${bag_name}"
        failed_count=$((failed_count + 1))

    fi

done

echo
echo "============================================================"
echo "Processamento concluído"
echo "============================================================"
echo "Bags processadas com sucesso: ${processed_count}"
echo "Bags com erro: ${failed_count}"
echo "Dados: ${EXPERIMENT_DIR}/processed_data"
echo "Figuras: ${EXPERIMENT_DIR}/figures"
echo "============================================================"
