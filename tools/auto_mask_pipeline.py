import argparse
import json
import os
import time
from datetime import datetime
from typing import Dict, List

import cv2
import numpy as np

try:
    from tools.aura_coarse_mask import run_coarse_mask_generation
    from tools.gic_refine_mask import run_refine_mask_generation
    from tools.visualize_auto_mask_debug import generate_debug_panels_and_report
except Exception:
    import sys

    _TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
    if _TOOLS_DIR not in sys.path:
        sys.path.append(_TOOLS_DIR)
    from aura_coarse_mask import run_coarse_mask_generation
    from gic_refine_mask import run_refine_mask_generation
    from visualize_auto_mask_debug import generate_debug_panels_and_report


def _ensure(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _parse_ids(text: str) -> List[int]:
    if text is None:
        return []
    value = str(text).strip()
    if value == "" or value.lower() == "none":
        return []
    return [int(item.strip()) for item in value.replace(";", ",").split(",") if item.strip()]


def _resolve_max_components(text: str, target_ids: List[int]) -> int:
    value = str(text).strip().lower()
    if value in ["", "0", "none", "off", "false"]:
        return 0
    if value == "auto":
        return max(0, len(target_ids))
    return int(value)


def _read_iterations(arg_iterations: int) -> int:
    if arg_iterations is not None and int(arg_iterations) > 0:
        return int(arg_iterations)
    cfg_path = os.path.join("config", "object_distill", "train_distill.json")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Missing iterations config: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as file:
        config = json.load(file)
    iterations = int(config.get("iterations", -1))
    if iterations <= 0:
        raise RuntimeError("Invalid iterations in config/object_distill/train_distill.json")
    return iterations


def _infer_dataset_scene(source_path: str) -> Dict[str, str]:
    scene = os.path.basename(source_path.rstrip("/\\"))
    dataset = os.path.basename(os.path.dirname(source_path.rstrip("/\\")))
    if scene == "" or dataset == "":
        raise RuntimeError(f"Unable to infer dataset/scene from source_path: {source_path}")
    return {"dataset": dataset, "scene": scene}


def _read_circle_radius(source_path: str) -> float:
    info = _infer_dataset_scene(source_path)
    cfg_path = os.path.join("config", "object_removal", info["dataset"], f"{info['scene']}.json")
    if not os.path.isfile(cfg_path):
        return 1.0
    try:
        with open(cfg_path, "r", encoding="utf-8") as file:
            config = json.load(file)
        return float(config.get("circle_radius", 1.0))
    except Exception:
        return 1.0


def _save_mask_png(mask01: np.ndarray, path: str) -> None:
    cv2.imwrite(path, mask01.astype(np.uint8) * 255)


def _component_count(mask01: np.ndarray) -> int:
    num_labels, _, _, _ = cv2.connectedComponentsWithStats(mask01.astype(np.uint8), connectivity=8)
    return max(0, int(num_labels - 1))


def _write_final_nbs_coverage_overlays(
    overlays_dir: str,
    frame_ids: List[str],
    final_masks: Dict[str, np.ndarray],
    removed_render_dir: str,
) -> None:
    out_dir = os.path.join(overlays_dir, "final_nbs_coverage")
    _ensure(out_dir)

    for frame_id in frame_ids:
        if frame_id not in final_masks:
            continue

        mask = (final_masks[frame_id] > 0).astype(np.uint8)
        height, width = mask.shape
        image = cv2.imread(os.path.join(removed_render_dir, f"{frame_id}.png"), cv2.IMREAD_COLOR)
        if image is None:
            image = np.zeros((height, width, 3), dtype=np.uint8)
        elif image.shape[:2] != (height, width):
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)

        color_layer = np.zeros_like(image, dtype=np.uint8)
        color_layer[:, :] = (0, 210, 210)
        overlay = image.copy()
        active = mask > 0
        if np.any(active):
            blended = cv2.addWeighted(image, 0.52, color_layer, 0.48, 0)
            overlay[active] = blended[active]

        cv2.imwrite(os.path.join(out_dir, f"final_nbs_coverage_{frame_id}.png"), overlay)


def main() -> None:
    parser = argparse.ArgumentParser(description="ProSuMask-360 automatic mask pipeline")
    parser.add_argument("-s", "--source_path", type=str, required=True)
    parser.add_argument("-m", "--model_path", type=str, required=True)
    parser.add_argument("-r", "--resolution", type=int, required=True)

    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--target_id", type=str, default="")
    parser.add_argument("--target_surronding_id", type=str, default="")

    parser.add_argument("--aggregate_threshold", type=float, default=0.45)
    parser.add_argument("--visibility_threshold", type=float, default=2.0)
    parser.add_argument("--morph_open", type=int, default=1)
    parser.add_argument("--morph_close", type=int, default=3)
    parser.add_argument("--min_component_area", type=int, default=64)
    parser.add_argument("--depth_tolerance", type=float, default=0.03)
    parser.add_argument("--sample_stride", type=int, default=2)
    parser.add_argument("--core_dark_threshold", type=int, default=26)
    parser.add_argument("--core_dilate", type=int, default=3)
    parser.add_argument("--non_core_support_threshold", type=float, default=1.0)
    parser.add_argument("--core_anchor_dilate", type=int, default=4)
    parser.add_argument("--core_open", type=int, default=1)
    parser.add_argument("--leak_max_area", type=int, default=1200)
    parser.add_argument("--leak_aspect_threshold", type=float, default=0.22)
    parser.add_argument("--leak_fill_threshold", type=float, default=0.45)
    parser.add_argument("--target_anchor_ratio", type=float, default=2.2)
    parser.add_argument("--local_anchor_ratio", type=float, default=1.2)
    parser.add_argument("--max_final_components", type=str, default="auto")
    parser.add_argument("--save_debug", action="store_true")
    args = parser.parse_args()

    if not os.path.isdir(args.source_path):
        raise FileNotFoundError(f"source_path not found: {args.source_path}")
    if not os.path.isdir(args.model_path):
        raise FileNotFoundError(f"model_path not found: {args.model_path}")

    iterations = _read_iterations(args.iterations)
    circle_radius = _read_circle_radius(args.source_path)
    target_ids = _parse_ids(args.target_id)
    surrounding_ids = _parse_ids(args.target_surronding_id)
    max_final_components = _resolve_max_components(args.max_final_components, target_ids)
    target_component_floor = max(0, len(target_ids))

    auto_mask_root = os.path.join(args.model_path, "auto_mask")
    final_dir = os.path.join(auto_mask_root, "final_masks")
    overlays_dir = os.path.join(auto_mask_root, "overlays")
    logs_dir = os.path.join(auto_mask_root, "logs")
    for path in [auto_mask_root, final_dir, overlays_dir, logs_dir]:
        _ensure(path)

    run_meta = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": "ProSuMask-360",
        "source_path": args.source_path,
        "model_path": args.model_path,
        "resolution": int(args.resolution),
        "iterations": int(iterations),
        "target_id": target_ids,
        "target_surronding_id": surrounding_ids,
        "aggregate_threshold": float(args.aggregate_threshold),
        "visibility_threshold": float(args.visibility_threshold),
        "morph_open": int(args.morph_open),
        "morph_close": int(args.morph_close),
        "min_component_area": int(args.min_component_area),
        "depth_tolerance": float(args.depth_tolerance),
        "sample_stride": int(args.sample_stride),
        "core_dark_threshold": int(args.core_dark_threshold),
        "core_dilate": int(args.core_dilate),
        "non_core_support_threshold": float(args.non_core_support_threshold),
        "core_anchor_dilate": int(args.core_anchor_dilate),
        "core_open": int(args.core_open),
        "leak_max_area": int(args.leak_max_area),
        "leak_aspect_threshold": float(args.leak_aspect_threshold),
        "leak_fill_threshold": float(args.leak_fill_threshold),
        "target_anchor_ratio": float(args.target_anchor_ratio),
        "local_anchor_ratio": float(args.local_anchor_ratio),
        "max_final_components": int(max_final_components),
        "max_final_components_mode": str(args.max_final_components),
        "target_component_floor": int(target_component_floor),
        "circle_radius": float(circle_radius),
        "save_debug": bool(args.save_debug),
    }
    with open(os.path.join(logs_dir, "run_meta.json"), "w", encoding="utf-8") as file:
        json.dump(run_meta, file, indent=2)

    stage_a_start = time.perf_counter()
    coarse_out = run_coarse_mask_generation(
        source_path=args.source_path,
        model_path=args.model_path,
        iterations=iterations,
        auto_mask_root=auto_mask_root,
        aggregate_threshold=args.aggregate_threshold,
        morph_open=args.morph_open,
        morph_close=args.morph_close,
        min_component_area=args.min_component_area,
        save_debug=args.save_debug,
        circle_radius=circle_radius,
        sample_stride=args.sample_stride,
        target_ids=target_ids,
    )
    stage_a_time = time.perf_counter() - stage_a_start

    frame_ids = coarse_out["frame_ids"]
    coarse_masks = coarse_out["coarse_masks"]
    local_seed_masks = coarse_out["local_seed_masks"]
    target_hole_masks = coarse_out.get("target_hole_masks", {})
    depth_removed = coarse_out["depth_removed"]
    cameras = coarse_out["cameras"]
    removed_render_dir = coarse_out["removed_render_dir"]

    stage_b_start = time.perf_counter()
    refine_out = run_refine_mask_generation(
        frame_ids=frame_ids,
        coarse_masks=coarse_masks,
        local_seed_masks=local_seed_masks,
        depth_removed=depth_removed,
        cameras=cameras,
        removed_render_dir=removed_render_dir,
        auto_mask_root=auto_mask_root,
        visibility_threshold=args.visibility_threshold,
        morph_open=max(0, args.morph_open - 1),
        morph_close=max(0, args.morph_close - 1),
        min_component_area=args.min_component_area,
        depth_tolerance=args.depth_tolerance,
        sample_stride=args.sample_stride,
        save_debug=args.save_debug,
        core_dark_threshold=args.core_dark_threshold,
        core_dilate=args.core_dilate,
        non_core_support_threshold=args.non_core_support_threshold,
        core_anchor_dilate=args.core_anchor_dilate,
        core_open=args.core_open,
        leak_max_area=args.leak_max_area,
        leak_aspect_threshold=args.leak_aspect_threshold,
        leak_fill_threshold=args.leak_fill_threshold,
        target_anchor_ratio=args.target_anchor_ratio,
        local_anchor_ratio=args.local_anchor_ratio,
        max_final_components=max_final_components,
        target_component_floor=target_component_floor,
        target_hole_masks=target_hole_masks,
    )
    stage_b_time = time.perf_counter() - stage_b_start

    refine_timings = refine_out.get("timings", {})
    stage_b_pre_component_time = float(refine_timings.get("stage_b_pre_component_time", stage_b_time))
    component_control_time = float(
        refine_timings.get("component_control_time", max(0.0, stage_b_time - stage_b_pre_component_time))
    )
    stage_a_stage_b_pre_component_time = stage_a_time + stage_b_pre_component_time
    mask_total_time = stage_a_time + stage_b_time

    refined_masks = refine_out["refined_masks"]
    stats_rows = refine_out["stats_rows"]
    warnings = list(refine_out.get("warnings", []))
    final_masks: Dict[str, np.ndarray] = {}
    summary_rows = []

    for frame_id in frame_ids:
        coarse = (coarse_masks[frame_id] > 0).astype(np.uint8)
        refined = (refined_masks[frame_id] > 0).astype(np.uint8)
        coarse_area = int(coarse.sum())
        refined_area = int(refined.sum())

        if coarse_area <= 0:
            raise AssertionError(f"Assertion failed: coarse area <= 0 at frame {frame_id}")

        if refined_area > int(coarse_area * 1.05):
            warnings.append(
                f"{frame_id}: refined area ({refined_area}) > coarse*1.05 "
                f"({int(coarse_area * 1.05)}), clamp to coarse"
            )
            refined = refined & coarse
            refined_area = int(refined.sum())

        area_ratio = float(refined_area) / float(max(1, coarse_area))
        if area_ratio < 0.08:
            warnings.append(f"{frame_id}: refined area dropped abruptly ({area_ratio:.4f} of coarse)")

        if refined_area == 0:
            warnings.append(f"{frame_id}: refined empty, fallback to coarse")
            final = coarse.copy()
        else:
            final = refined.copy()

        final_area = int(final.sum())
        if final_area <= 0:
            raise AssertionError(f"Assertion failed: final mask empty at frame {frame_id}")

        final_masks[frame_id] = final
        _save_mask_png(final, os.path.join(final_dir, f"{frame_id}.png"))
        summary_rows.append(
            {
                "frame_id": frame_id,
                "coarse_area": coarse_area,
                "refined_area": refined_area,
                "final_area": final_area,
                "area_ratio": area_ratio,
                "components_final": _component_count(final),
            }
        )

    _write_final_nbs_coverage_overlays(overlays_dir, frame_ids, final_masks, removed_render_dir)

    generate_debug_panels_and_report(
        frame_ids=frame_ids,
        removed_render_dir=removed_render_dir,
        coarse_masks=coarse_masks,
        refined_masks=refined_masks,
        final_masks=final_masks,
        stats_rows=stats_rows,
        auto_mask_root=auto_mask_root,
        top_k=10,
    )

    with open(os.path.join(logs_dir, "pipeline_summary.json"), "w", encoding="utf-8") as file:
        json.dump(
            {
                "run_meta": run_meta,
                "summary_rows": summary_rows,
                "warning_count": len(warnings),
            },
            file,
            indent=2,
        )

    with open(os.path.join(logs_dir, "warnings.txt"), "w", encoding="utf-8") as file:
        for warning in warnings:
            file.write(warning + "\n")

    with open(os.path.join(logs_dir, "runtime.txt"), "w", encoding="utf-8") as file:
        file.write(f"stage_a_time={stage_a_time:.6f}\n")
        file.write(f"stage_b_time={stage_b_time:.6f}\n")
        file.write(f"mask_total_time={mask_total_time:.6f}\n")
        file.write(f"stage_b_pre_component_time={stage_b_pre_component_time:.6f}\n")
        file.write(f"component_control_time={component_control_time:.6f}\n")
        file.write(f"stage_a_stage_b_pre_component_time={stage_a_stage_b_pre_component_time:.6f}\n")

    print(f"[auto_mask_pipeline] Done. frames={len(frame_ids)} warnings={len(warnings)}")


if __name__ == "__main__":
    main()
