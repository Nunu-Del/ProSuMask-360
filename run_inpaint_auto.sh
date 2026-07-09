#!/bin/bash
set -e

# --- Configuration ---
dataset_name="${DATASET_NAME:-inpaint360}"
scene="${SCENE:-car}"

if [ -n "${RESOLUTION:-}" ]; then
    resolution="${RESOLUTION}"
else
    run_meta="output/${dataset_name}/${scene}/auto_mask/logs/run_meta.json"
    if [ -f "${run_meta}" ]; then
        resolution="$(python -c "import json; print(json.load(open('${run_meta}', 'r'))['resolution'])")"
    else
        resolution=4
        echo "[run_inpaint_auto] WARNING: ${run_meta} not found; falling back to resolution=${resolution}" >&2
    fi
fi

# Auto-mask prepare knobs (compatible with official enlarge behavior)
expand_pixels="${EXPAND_PIXELS:-10}"
min_area="${MIN_AREA:-50}"

mask_dir="${MASK_DIR:-output/${dataset_name}/${scene}/auto_mask/final_masks}"
if [ ! -d "${mask_dir}" ]; then
    echo "[run_inpaint_auto] ERROR: mask directory not found: ${mask_dir}" >&2
    exit 1
fi

echo "[run_inpaint_auto] Dataset: ${dataset_name}"
echo "[run_inpaint_auto] Scene: ${scene}"
echo "[run_inpaint_auto] Resolution: ${resolution}"
echo "[run_inpaint_auto] Using mask dir: ${mask_dir}"

# 1. LaMa Inpainting (Depth and Color)
python tools/prepare_lama_data_auto.py \
    -s data/${dataset_name}/${scene} \
    -m output/${dataset_name}/${scene} \
    -r ${resolution} \
    --inpaint2lama \
    --mask_dir "${mask_dir}" \
    --expand_pixels ${expand_pixels} \
    --min_area ${min_area}

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lama
cd LaMa
export TORCH_HOME=$(pwd) && export PYTHONPATH=$(pwd)
python bin/predict_color.py --data_name 360_${scene}_virtual
python bin/predict_depth.py --data_name 360_${scene}_virtual
cd ..

python tools/prepare_lama_data_auto.py \
    -s data/${dataset_name}/${scene} \
    -m output/${dataset_name}/${scene} \
    -r ${resolution}

# 2. Colorful Point Cloud Fusion
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate inpaint360gs
python edit_object_removal_plyfusion.py -s data/${dataset_name}/${scene} -m output/${dataset_name}/${scene} --config_file config/object_removal/${dataset_name}/${scene}.json

# 3. Missing Area Optimization (3DGS Inpainting)
python edit_object_inpaint.py -s data/${dataset_name}/${scene} -m output/${dataset_name}/${scene} --config_file config/object_inpaint/${dataset_name}/${scene}.json --resolution ${resolution} --render_video

# 4. Performance Evaluation
if [ "$dataset_name" == "inpaint360" ]; then
    python tools/metrics_fid_masked.py -m output/${dataset_name}/${scene}
fi
