#!/bin/bash
set -e

GREEN='\033[0;32m'
NC='\033[0m'

############## "inpaint360" ##############
dataset_name="inpaint360"
scene="car"
resolution=4

# please correct here to correct one according your segmentation label
target_id="7"
target_surronding_id="None"
##########################################


################ "others" ################
# dataset_name="others"
# scene="kitchen"
# resolution=4
#
# target_id="14"
# target_surronding_id=None
###########################################

# Mask-quality parameters. Edit these only when scene-specific tuning is needed.
aggregate_threshold=0.45
visibility_threshold=2.0
non_core_support_threshold=1.0
depth_tolerance=0.03
sample_stride=2
morph_open=1
morph_close=3
min_component_area=64
core_dark_threshold=26
core_dilate=3
core_anchor_dilate=4
core_open=1
leak_max_area=1200
leak_aspect_threshold=0.22
leak_fill_threshold=0.45
target_anchor_ratio=2.2
local_anchor_ratio=1.2
max_final_components="auto"
save_debug=true

config_file="config/object_removal/${dataset_name}/${scene}.json"
source_path="data/${dataset_name}/${scene}"
model_path="output/${dataset_name}/${scene}"
target_only_surronding_id="None"
runtime_file="${model_path}/auto_mask/logs/runtime.txt"

surrounding_norm="${target_surronding_id:-}"
surrounding_norm="${surrounding_norm,,}"
if [[ -n "${surrounding_norm}" && "${surrounding_norm}" != "none" ]]; then
    has_surrounding=true
else
    has_surrounding=false
fi

init_config() {
    local surrounding_ids="$1"
    python tools/init_configs.py \
        --dataset_name "${dataset_name}" \
        --scene "${scene}" \
        --target_id "${target_id}" \
        --target_surronding_id "${surrounding_ids}"
}

run_removal() {
    python edit_object_removal.py \
        --source_path "${source_path}" \
        -m "${model_path}" \
        --config_file "${config_file}" \
        --render_video
}

run_virtual_pose() {
    local circle_arg="${1:-}"
    if [[ -n "${circle_arg}" && "${circle_arg}" != "-1" && "${circle_arg}" != "None" ]]; then
        python tools/virtual_pose.py \
            -s "${source_path}" \
            -m "${model_path}" \
            --config_file "${config_file}" \
            --circle_radius "${circle_arg}"
    else
        python tools/virtual_pose.py \
            -s "${source_path}" \
            -m "${model_path}" \
            --config_file "${config_file}"
    fi
}

read_circle_radius() {
    python -c "import json; print(json.load(open('${config_file}', 'r')).get('circle_radius', -1))"
}

run_auto_mask() {
    local surrounding_ids_for_log="$1"
    local runtime_dir
    local mask_start
    local mask_end
    local mask_total_time
    local -a auto_mask_cmd

    runtime_dir="$(dirname "${runtime_file}")"
    mkdir -p "${runtime_dir}"
    rm -f "${runtime_file}"

    mask_start="$(date +%s)"
    auto_mask_cmd=(
        python tools/auto_mask_pipeline.py
        -s "${source_path}"
        -m "${model_path}"
        -r "${resolution}"
        --target_id "${target_id}"
        --target_surronding_id "${surrounding_ids_for_log}"
        --aggregate_threshold "${aggregate_threshold}"
        --visibility_threshold "${visibility_threshold}"
        --morph_open "${morph_open}"
        --morph_close "${morph_close}"
        --min_component_area "${min_component_area}"
        --depth_tolerance "${depth_tolerance}"
        --sample_stride "${sample_stride}"
        --core_dark_threshold "${core_dark_threshold}"
        --core_dilate "${core_dilate}"
        --non_core_support_threshold "${non_core_support_threshold}"
        --core_anchor_dilate "${core_anchor_dilate}"
        --core_open "${core_open}"
        --leak_max_area "${leak_max_area}"
        --leak_aspect_threshold "${leak_aspect_threshold}"
        --leak_fill_threshold "${leak_fill_threshold}"
        --target_anchor_ratio "${target_anchor_ratio}"
        --local_anchor_ratio "${local_anchor_ratio}"
        --max_final_components "${max_final_components}"
    )
    if [[ "${save_debug}" == "true" ]]; then
        auto_mask_cmd+=(--save_debug)
    fi
    "${auto_mask_cmd[@]}"
    mask_end="$(date +%s)"

    if [[ ! -f "${runtime_file}" ]]; then
        mask_total_time=$((mask_end - mask_start))
        {
            echo "stage_a_time=${mask_total_time}"
            echo "stage_b_time=0"
            echo "mask_total_time=${mask_total_time}"
            echo "stage_b_pre_component_time=0"
            echo "component_control_time=0"
            echo "stage_a_stage_b_pre_component_time=${mask_total_time}"
        } > "${runtime_file}"
    fi
}

if [[ "${has_surrounding}" == "true" ]]; then
    echo -e "${GREEN}==> Stage A: target-only removal for automatic mask generation. Target ID: ${target_id}${NC}"
    init_config "${target_only_surronding_id}"
    run_removal
    run_virtual_pose
    auto_mask_circle_radius="$(read_circle_radius)"
    run_auto_mask "${target_only_surronding_id}"

    echo -e "${GREEN}==> Stage B: rebuild removal outputs with temporary surrounding IDs: ${target_surronding_id}${NC}"
    init_config "${target_surronding_id}"
    run_removal
    run_virtual_pose "${auto_mask_circle_radius}"
else
    echo -e "${GREEN}==> Step 1: Initializing configuration for Target ID: ${target_id}...${NC}"
    init_config "${target_surronding_id}"
    run_removal
    run_virtual_pose
    run_auto_mask "${target_surronding_id}"
fi

echo -e "${GREEN}==> Auto mask pipeline finished.${NC}"
