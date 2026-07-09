import csv
import os
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np

try:
    from tools.aura_coarse_mask import _kernel, _fill_holes, _remove_small_components, overlay_mask, VirtualCamera
except Exception:
    import sys

    _TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
    if _TOOLS_DIR not in sys.path:
        sys.path.append(_TOOLS_DIR)
    from aura_coarse_mask import _kernel, _fill_holes, _remove_small_components, overlay_mask, VirtualCamera


def _component_count(mask01: np.ndarray) -> int:
    num_labels, _, _, _ = cv2.connectedComponentsWithStats(mask01.astype(np.uint8), connectivity=8)
    return max(0, int(num_labels - 1))


def _project_background_support(
    src_bg_mask01: np.ndarray,
    src_depth: np.ndarray,
    src_cam: VirtualCamera,
    tgt_depth: np.ndarray,
    tgt_cam: VirtualCamera,
    depth_tolerance: float,
    sample_stride: int,
) -> np.ndarray:
    ys, xs = np.where(src_bg_mask01 > 0)
    if ys.size == 0:
        return np.zeros_like(tgt_depth, dtype=np.float32)

    step = max(1, int(sample_stride))
    ys = ys[::step]
    xs = xs[::step]

    z = src_depth[ys, xs]
    valid = z > 1e-6
    if not np.any(valid):
        return np.zeros_like(tgt_depth, dtype=np.float32)

    ys = ys[valid]
    xs = xs[valid]
    z = z[valid]

    fx, fy = src_cam.K[0, 0], src_cam.K[1, 1]
    cx, cy = src_cam.K[0, 2], src_cam.K[1, 2]

    x_cam = (xs.astype(np.float32) - cx) * z / fx
    y_cam = (ys.astype(np.float32) - cy) * z / fy
    pts_cam = np.stack([x_cam, y_cam, z], axis=1)

    pts_cam_h = np.concatenate([pts_cam, np.ones((pts_cam.shape[0], 1), dtype=np.float32)], axis=1)
    pts_world = (src_cam.c2w @ pts_cam_h.T).T[:, :3]

    pts_world_h = np.concatenate([pts_world, np.ones((pts_world.shape[0], 1), dtype=np.float32)], axis=1)
    pts_t_cam = (tgt_cam.w2c @ pts_world_h.T).T[:, :3]

    zt = pts_t_cam[:, 2]
    front = zt > 1e-6
    if not np.any(front):
        return np.zeros_like(tgt_depth, dtype=np.float32)

    pts_t_cam = pts_t_cam[front]
    zt = zt[front]

    fx_t, fy_t = tgt_cam.K[0, 0], tgt_cam.K[1, 1]
    cx_t, cy_t = tgt_cam.K[0, 2], tgt_cam.K[1, 2]

    u = np.round((pts_t_cam[:, 0] * fx_t / zt) + cx_t).astype(np.int32)
    v = np.round((pts_t_cam[:, 1] * fy_t / zt) + cy_t).astype(np.int32)

    inb = (u >= 0) & (u < tgt_cam.width) & (v >= 0) & (v < tgt_cam.height)
    if not np.any(inb):
        return np.zeros_like(tgt_depth, dtype=np.float32)

    u = u[inb]
    v = v[inb]
    zt = zt[inb]

    lin = v.astype(np.int64) * int(tgt_cam.width) + u.astype(np.int64)
    order = np.lexsort((zt, lin))
    lin_sorted = lin[order]
    z_sorted = zt[order]

    first = np.ones_like(lin_sorted, dtype=bool)
    first[1:] = lin_sorted[1:] != lin_sorted[:-1]
    lin_unique = lin_sorted[first]
    z_unique = z_sorted[first]

    tgt_flat = tgt_depth.reshape(-1)
    tgt_z = tgt_flat[lin_unique]

    # Strong support when reprojected depth is consistent with target visible depth.
    valid_tgt = tgt_z > 1e-6
    strong = np.zeros_like(z_unique, dtype=np.float32)
    if np.any(valid_tgt):
        tol = np.maximum(float(depth_tolerance), np.abs(tgt_z[valid_tgt]) * float(depth_tolerance))
        consistent = np.abs(z_unique[valid_tgt] - tgt_z[valid_tgt]) <= tol
        strong_idx = np.where(valid_tgt)[0][consistent]
        strong[strong_idx] = 1.0

    # Weak support for target-hole pixels; require multi-view accumulation to remove.
    weak = (~valid_tgt)
    strong[weak] = 0.5

    support = np.zeros_like(tgt_flat, dtype=np.float32)
    np.add.at(support, lin_unique, strong)
    return support.reshape(tgt_depth.shape)


def _coarse_vs_refined_vis(image_bgr: np.ndarray, coarse01: np.ndarray, refined01: np.ndarray) -> np.ndarray:
    vis = image_bgr.copy()
    removed = (coarse01 > 0) & (refined01 == 0)
    kept = refined01 > 0

    removed_color = np.zeros_like(vis)
    removed_color[:, :] = (20, 20, 255)
    kept_color = np.zeros_like(vis)
    kept_color[:, :] = (40, 220, 40)

    vis[removed] = cv2.addWeighted(vis, 0.45, removed_color, 0.55, 0)[removed]
    vis[kept] = cv2.addWeighted(vis, 0.5, kept_color, 0.5, 0)[kept]
    return vis


def _keep_components_touching(mask01: np.ndarray, anchor01: np.ndarray) -> np.ndarray:
    mask = (mask01 > 0).astype(np.uint8)
    anchor = (anchor01 > 0).astype(np.uint8)
    if int(np.sum(mask)) <= 0 or int(np.sum(anchor)) <= 0:
        return mask

    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = np.zeros_like(mask, dtype=np.uint8)
    kept_any = False
    for comp_id in range(1, num_labels):
        comp = labels == comp_id
        if np.any(anchor[comp] > 0):
            out[comp] = 1
            kept_any = True

    if kept_any:
        return out.astype(np.uint8)
    return mask


def _prune_high_support_components(
    mask01: np.ndarray,
    support: np.ndarray,
    core_keep: np.ndarray,
    local_seed01: np.ndarray,
    min_component_area: int,
    visibility_threshold: float,
    max_keep_components: int = 4,
) -> Tuple[np.ndarray, int]:
    mask = (mask01 > 0).astype(np.uint8)
    if int(mask.sum()) <= 0:
        return mask, 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    area_floor = max(48, int(min_component_area))

    comps = []
    for comp_id in range(1, num_labels):
        area = int(stats[comp_id, cv2.CC_STAT_AREA])
        if area < area_floor:
            continue
        comp = labels == comp_id
        mean_support = float(np.mean(support[comp])) if np.any(comp) else 1e9
        overlap_core = bool(np.any(core_keep[comp] > 0))
        seed_ratio = float(np.mean((local_seed01 > 0)[comp])) if np.any(comp) else 0.0
        comps.append((comp_id, area, mean_support, overlap_core, seed_ratio))

    if len(comps) <= 1:
        return mask, 0

    keep_ids = set()
    if len(comps) > 12:
        # In heavily fragmented cases, retain components with low support and high local-seed consistency.
        comps_sorted = sorted(comps, key=lambda x: (x[2] - 0.80 * x[4], -x[1]))
        topk = max(1, min(int(max_keep_components), len(comps_sorted)))
        for item in comps_sorted[:topk]:
            keep_ids.add(int(item[0]))
        for item in comps:
            if item[3] or item[4] >= 0.28:
                keep_ids.add(int(item[0]))
    else:
        min_support = min(x[2] for x in comps)
        margin = max(0.35, float(visibility_threshold) * 0.25)
        for comp_id, _, mean_support, overlap_core, seed_ratio in comps:
            if overlap_core or seed_ratio >= 0.20 or (mean_support <= (min_support + margin)):
                keep_ids.add(int(comp_id))

    if len(keep_ids) == 0:
        best = min(comps, key=lambda x: x[2])
        keep_ids.add(int(best[0]))

    out = np.zeros_like(mask, dtype=np.uint8)
    for comp_id in keep_ids:
        out[labels == comp_id] = 1

    removed = max(0, len(comps) - len(keep_ids))
    return out.astype(np.uint8), int(removed)


def _prune_high_support_non_core_components(
    mask01: np.ndarray,
    support: np.ndarray,
    core_keep: np.ndarray,
    high_threshold: float,
    min_component_area: int,
    min_high_ratio: float = 0.55,
) -> Tuple[np.ndarray, int, int]:
    mask = (mask01 > 0).astype(np.uint8)
    if int(mask.sum()) <= 0:
        return mask, 0, 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = mask.copy().astype(np.uint8)
    area_floor = max(1, int(min_component_area))
    removed_components = 0
    removed_pixels = 0
    high_support = support >= float(high_threshold)

    for comp_id in range(1, num_labels):
        area = int(stats[comp_id, cv2.CC_STAT_AREA])
        if area < area_floor:
            continue
        comp = labels == comp_id
        if np.any(core_keep[comp] > 0):
            continue
        high_ratio = float(np.mean(high_support[comp])) if np.any(comp) else 0.0
        mean_support = float(np.mean(support[comp])) if np.any(comp) else 0.0
        if high_ratio >= float(min_high_ratio) or mean_support >= float(high_threshold):
            out[comp] = 0
            removed_components += 1
            removed_pixels += area

    return out.astype(np.uint8), int(removed_components), int(removed_pixels)


def _prune_support_group_outliers(
    mask01: np.ndarray,
    coarse01: np.ndarray,
    support: np.ndarray,
    core_keep: np.ndarray,
    target_hole: np.ndarray,
    local_seed01: np.ndarray,
    low_threshold: float,
    high_threshold: float,
    min_component_area: int,
    target_component_floor: int = 0,
) -> Tuple[np.ndarray, int, int, int, int, List[Dict[str, object]]]:
    mask = (mask01 > 0).astype(np.uint8)
    coarse = (coarse01 > 0).astype(np.uint8)
    if int(mask.sum()) <= 0 or int(coarse.sum()) <= 0:
        return mask, 0, 0, 0, 0, []

    num_coarse, coarse_labels, _, _ = cv2.connectedComponentsWithStats(coarse, connectivity=8)
    num_refined, refined_labels, refined_stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_coarse <= 1 or num_refined <= 1:
        return mask, 0, 0, 0, 0, []

    low_support = support <= float(low_threshold)
    high_support = support >= float(high_threshold)
    local_seed = (local_seed01 > 0).astype(np.uint8) if local_seed01 is not None else np.zeros_like(mask)
    out = mask.copy().astype(np.uint8)
    rows: List[Dict[str, object]] = []
    removed_candidates: List[Dict[str, object]] = []
    removed_components = 0
    removed_pixels = 0
    recovered_components = 0
    recovered_pixels = 0

    for coarse_id in range(1, num_coarse):
        coarse_region = coarse_labels == coarse_id
        comp_ids = np.unique(refined_labels[coarse_region & (mask > 0)])
        comp_ids = [int(x) for x in comp_ids if int(x) > 0]
        if len(comp_ids) <= 0:
            continue

        comps = []
        for comp_id in comp_ids:
            area = int(refined_stats[comp_id, cv2.CC_STAT_AREA])
            if area <= 0:
                continue
            x = int(refined_stats[comp_id, cv2.CC_STAT_LEFT])
            y = int(refined_stats[comp_id, cv2.CC_STAT_TOP])
            w = int(refined_stats[comp_id, cv2.CC_STAT_WIDTH])
            h = int(refined_stats[comp_id, cv2.CC_STAT_HEIGHT])
            comp = refined_labels == comp_id
            support_values = support[comp]
            mean_support = float(np.mean(support_values)) if support_values.size > 0 else 0.0
            median_support = float(np.median(support_values)) if support_values.size > 0 else 0.0
            min_support = float(np.min(support_values)) if support_values.size > 0 else 0.0
            max_support = float(np.max(support_values)) if support_values.size > 0 else 0.0
            low_ratio = float(np.mean(low_support[comp])) if np.any(comp) else 0.0
            high_ratio = float(np.mean(high_support[comp])) if np.any(comp) else 0.0
            core_touch = bool(np.any(core_keep[comp] > 0))
            target_touch = bool(np.any(target_hole[comp] > 0))
            local_touch = bool(np.any(local_seed[comp] > 0))
            comps.append(
                {
                    "id": comp_id,
                    "area": area,
                    "bbox_x": x,
                    "bbox_y": y,
                    "bbox_w": w,
                    "bbox_h": h,
                    "mean": mean_support,
                    "median": median_support,
                    "min": min_support,
                    "max": max_support,
                    "low_ratio": low_ratio,
                    "high_ratio": high_ratio,
                    "core_touch": core_touch,
                    "target_touch": target_touch,
                    "local_touch": local_touch,
                    "action": "kept_single",
                    "reason": "",
                }
            )

        if len(comps) <= 0:
            continue

        group_size = len(comps)
        mean_values = [float(item["mean"]) for item in comps]
        min_mean = min(mean_values)
        low_group = [item for item in comps if float(item["mean"]) <= min_mean + 0.10]
        if len(low_group) <= 0:
            low_group = [min(comps, key=lambda item: float(item["mean"]))]

        low_ref = max(float(item["low_ratio"]) for item in low_group)
        high_ref = min(float(item["high_ratio"]) for item in low_group)
        mean_cutoff = max(float(high_threshold) * 0.25, min_mean + 0.16)
        absolute_cutoff = float(high_threshold) * 0.45

        for item in comps:
            action = "kept_low_group"
            reason = "single_or_close"

            if group_size > 1:
                low_gap = float(low_ref) - float(item["low_ratio"])
                high_gap = float(item["high_ratio"]) - float(high_ref)
                mean_gap = float(item["mean"]) - float(min_mean)
                relative_outlier = (
                    float(item["mean"]) >= mean_cutoff
                    and low_gap >= 0.12
                    and high_gap >= 0.10
                )
                absolute_outlier = (
                    float(item["mean"]) >= absolute_cutoff
                    and float(item["high_ratio"]) >= 0.25
                    and low_gap >= 0.08
                )

                if bool(item["core_touch"]):
                    action = "kept_core_protected"
                    reason = "core_touch"
                elif relative_outlier or absolute_outlier:
                    comp = refined_labels == int(item["id"])
                    out[comp] = 0
                    removed_components += 1
                    removed_pixels += int(item["area"])
                    action = "removed_support_outlier"
                    reason = "relative_high" if relative_outlier else "absolute_high"
                    removed_candidates.append(
                        {
                            "coarse_component_id": int(coarse_id),
                            "refined_component_id": int(item["id"]),
                            "area": int(item["area"]),
                            "mean": float(item["mean"]),
                            "low_ratio": float(item["low_ratio"]),
                            "high_ratio": float(item["high_ratio"]),
                            "target_touch": bool(item["target_touch"]),
                            "local_touch": bool(item["local_touch"]),
                        }
                    )
                else:
                    action = "kept_low_group"
                    reason = f"mean_gap={mean_gap:.4f}"

            item["action"] = action
            item["reason"] = reason
            rows.append(
                {
                    "coarse_component_id": int(coarse_id),
                    "refined_component_id": int(item["id"]),
                    "coarse_group_size": int(group_size),
                    "area": int(item["area"]),
                    "bbox_x": int(item["bbox_x"]),
                    "bbox_y": int(item["bbox_y"]),
                    "bbox_w": int(item["bbox_w"]),
                    "bbox_h": int(item["bbox_h"]),
                    "median_support": float(item["median"]),
                    "mean_support": float(item["mean"]),
                    "min_support": float(item["min"]),
                    "max_support": float(item["max"]),
                    "low_support_ratio": float(item["low_ratio"]),
                    "high_support_ratio": float(item["high_ratio"]),
                    "low_group_ref_ratio": float(low_ref),
                    "high_group_ref_ratio": float(high_ref),
                    "support_mean_cutoff": float(mean_cutoff),
                    "core_touch": int(bool(item["core_touch"])),
                    "target_hole_touch": int(bool(item["target_touch"])),
                    "local_seed_touch": int(bool(item["local_touch"])),
                    "support_group_action": str(item["action"]),
                    "support_group_reason": str(item["reason"]),
                    "low_support_threshold": float(low_threshold),
                    "high_support_threshold": float(high_threshold),
                }
            )

    floor = max(0, int(target_component_floor))
    target_floor = 0
    if floor > 1 and len(removed_candidates) > 0:
        original_components = _component_count(mask)
        target_floor = min(floor, int(original_components))
        current_components = _component_count(out)
        if current_components < target_floor:
            max_recover_mean = max(float(high_threshold) * 0.36, 0.36)
            recoverable = [
                item for item in removed_candidates
                if bool(item["target_touch"])
                and bool(item["local_touch"])
                and float(item["mean"]) <= max_recover_mean
                and float(item["high_ratio"]) <= 0.30
                and float(item["low_ratio"]) >= 0.70
            ]
            recoverable = sorted(
                recoverable,
                key=lambda item: (
                    float(item["mean"]),
                    -float(item["low_ratio"]),
                    -int(item["area"]),
                ),
            )

            for item in recoverable:
                if current_components >= target_floor:
                    break
                comp = refined_labels == int(item["refined_component_id"])
                candidate_out = out.copy()
                candidate_out[comp] = 1
                candidate_components = _component_count(candidate_out)
                if candidate_components <= current_components:
                    continue

                out = candidate_out
                current_components = candidate_components
                recovered_components += 1
                recovered_pixels += int(item["area"])
                removed_components = max(0, int(removed_components) - 1)
                removed_pixels = max(0, int(removed_pixels) - int(item["area"]))

                for row in rows:
                    if (
                        int(row["coarse_component_id"]) == int(item["coarse_component_id"])
                        and int(row["refined_component_id"]) == int(item["refined_component_id"])
                    ):
                        row["support_group_action"] = "recovered_component_floor"
                        row["support_group_reason"] = (
                            f"target_floor={target_floor}, mean={float(item['mean']):.4f}"
                        )
                        break

    if floor > 1:
        original_components = _component_count(mask)
        if target_floor <= 0:
            target_floor = min(floor, int(original_components))
        current_components = _component_count(out)
        if current_components > target_floor:
            active_rows_by_coarse: Dict[int, List[Dict[str, object]]] = {}
            for row in rows:
                action = str(row["support_group_action"])
                if action.startswith("removed_"):
                    continue
                comp = refined_labels == int(row["refined_component_id"])
                if not np.any(out[comp] > 0):
                    continue
                coarse_id = int(row["coarse_component_id"])
                active_rows_by_coarse.setdefault(coarse_id, []).append(row)

            excess_candidates: List[Dict[str, object]] = []
            for coarse_id, group_rows in active_rows_by_coarse.items():
                if len(group_rows) <= 1:
                    continue

                anchor_rows = [row for row in group_rows if int(row["target_hole_touch"]) > 0]
                if len(anchor_rows) <= 0:
                    anchor_rows = group_rows
                min_mean = min(float(row["mean_support"]) for row in anchor_rows)
                low_group_rows = [
                    row for row in anchor_rows
                    if float(row["mean_support"]) <= min_mean + 0.10
                ]
                if len(low_group_rows) <= 0:
                    low_group_rows = [
                        min(anchor_rows, key=lambda row: float(row["mean_support"]))
                    ]

                low_ref = max(float(row["low_support_ratio"]) for row in low_group_rows)
                high_ref = min(float(row["high_support_ratio"]) for row in low_group_rows)

                for row in group_rows:
                    if int(row["core_touch"]) > 0:
                        continue
                    if str(row["support_group_action"]) == "recovered_component_floor":
                        continue

                    mean_support = float(row["mean_support"])
                    low_ratio = float(row["low_support_ratio"])
                    high_ratio = float(row["high_support_ratio"])
                    low_gap = float(low_ref) - low_ratio
                    high_gap = high_ratio - float(high_ref)
                    mean_gap = mean_support - float(min_mean)
                    target_touch = int(row["target_hole_touch"]) > 0
                    no_target_candidate = not target_touch
                    relative_candidate = (
                        mean_gap >= 0.14
                        and low_gap >= 0.08
                        and high_gap >= 0.08
                    )
                    absolute_candidate = (
                        mean_support >= max(float(high_threshold) * 0.30, 0.30)
                        and high_ratio >= 0.22
                        and low_ratio <= 0.80
                    )

                    if not (no_target_candidate or relative_candidate or absolute_candidate):
                        continue

                    excess_candidates.append(
                        {
                            "row": row,
                            "coarse_component_id": int(coarse_id),
                            "refined_component_id": int(row["refined_component_id"]),
                            "area": int(row["area"]),
                            "target_touch": target_touch,
                            "mean": mean_support,
                            "low_ratio": low_ratio,
                            "high_ratio": high_ratio,
                            "low_gap": low_gap,
                            "high_gap": high_gap,
                            "mean_gap": mean_gap,
                            "reason": (
                                "no_target_touch"
                                if no_target_candidate
                                else ("relative_excess" if relative_candidate else "absolute_excess")
                            ),
                        }
                    )

            excess_candidates = sorted(
                excess_candidates,
                key=lambda item: (
                    0 if not bool(item["target_touch"]) else 1,
                    -float(item["mean"]),
                    -float(item["high_ratio"]),
                    float(item["low_ratio"]),
                    -int(item["area"]),
                ),
            )

            for item in excess_candidates:
                if current_components <= target_floor:
                    break
                comp = refined_labels == int(item["refined_component_id"])
                if not np.any(out[comp] > 0):
                    continue
                candidate_out = out.copy()
                candidate_out[comp] = 0
                candidate_components = _component_count(candidate_out)
                if candidate_components < target_floor or candidate_components >= current_components:
                    continue

                out = candidate_out
                current_components = candidate_components
                removed_components += 1
                removed_pixels += int(item["area"])
                row = item["row"]
                row["support_group_action"] = "removed_excess_support"
                row["support_group_reason"] = (
                    f"{item['reason']}, mean_gap={float(item['mean_gap']):.4f}, "
                    f"target_floor={target_floor}"
                )

    return (
        out.astype(np.uint8),
        int(removed_components),
        int(removed_pixels),
        int(recovered_components),
        int(recovered_pixels),
        rows,
    )


def _limit_components_by_area(
    mask01: np.ndarray,
    max_components: int,
    protect_anchor01: np.ndarray = None,
) -> Tuple[np.ndarray, int, int]:
    mask = (mask01 > 0).astype(np.uint8)
    limit = int(max_components)
    if limit <= 0 or int(mask.sum()) <= 0:
        return mask, 0, 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    comps = []
    anchor = None
    if protect_anchor01 is not None:
        anchor = (protect_anchor01 > 0).astype(np.uint8)

    for comp_id in range(1, num_labels):
        area = int(stats[comp_id, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        comp = labels == comp_id
        protected = bool(anchor is not None and np.any(anchor[comp] > 0))
        comps.append((comp_id, area, protected))

    if len(comps) <= limit:
        return mask, 0, 0

    comps_sorted = sorted(comps, key=lambda x: (-int(x[2]), -x[1]))
    keep_ids = set(int(x[0]) for x in comps_sorted[:limit])
    removed_area = int(sum(x[1] for x in comps if int(x[0]) not in keep_ids))

    out = np.zeros_like(mask, dtype=np.uint8)
    for comp_id in keep_ids:
        out[labels == comp_id] = 1

    return out.astype(np.uint8), int(len(comps) - len(keep_ids)), removed_area


def run_refine_mask_generation(
    frame_ids: List[str],
    coarse_masks: Dict[str, np.ndarray],
    local_seed_masks: Dict[str, np.ndarray],
    depth_removed: Dict[str, np.ndarray],
    cameras: Dict[str, VirtualCamera],
    removed_render_dir: str,
    auto_mask_root: str,
    visibility_threshold: float,
    morph_open: int,
    morph_close: int,
    min_component_area: int,
    depth_tolerance: float,
    sample_stride: int,
    save_debug: bool,
    core_dark_threshold: int,
    core_dilate: int,
    non_core_support_threshold: float,
    core_anchor_dilate: int,
    core_open: int,
    leak_max_area: int,
    leak_aspect_threshold: float,
    leak_fill_threshold: float,
    target_anchor_ratio: float = 2.2,
    local_anchor_ratio: float = 1.2,
    max_final_components: int = 0,
    target_component_floor: int = 0,
    target_hole_masks: Dict[str, np.ndarray] = None,
) -> Dict[str, object]:
    pre_component_dir = os.path.join(auto_mask_root, "refined_pre_component_masks")
    refined_dir = os.path.join(auto_mask_root, "refined_masks")
    overlays_dir = os.path.join(auto_mask_root, "overlays")
    scores_dir = os.path.join(auto_mask_root, "scores")
    logs_dir = os.path.join(auto_mask_root, "logs")
    for p in [pre_component_dir, refined_dir, overlays_dir, scores_dir, logs_dir]:
        os.makedirs(p, exist_ok=True)

    refined_masks: Dict[str, np.ndarray] = {}
    stats_rows = []
    component_support_rows = []
    warnings = []
    pre_component_stage_b_time = 0.0
    component_control_time = 0.0

    for tgt in frame_ids:
        frame_refine_start = time.perf_counter()
        component_limit_removed = 0
        component_limit_removed_pixels = 0
        support_component_removed = 0
        support_component_removed_pixels = 0
        support_group_removed = 0
        support_group_removed_pixels = 0
        support_group_recovered = 0
        support_group_recovered_pixels = 0

        coarse = (coarse_masks[tgt] > 0).astype(np.uint8)
        coarse_area = int(coarse.sum())
        if coarse_area <= 0:
            warnings.append(f"{tgt}: coarse area is zero before refine")
            coarse = local_seed_masks[tgt].copy().astype(np.uint8)
            coarse_area = int(coarse.sum())

        image_bgr = cv2.imread(os.path.join(removed_render_dir, f"{tgt}.png"), cv2.IMREAD_COLOR)
        if image_bgr is None:
            image_bgr = np.zeros((coarse.shape[0], coarse.shape[1], 3), dtype=np.uint8)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        target_hole = np.zeros_like(coarse, dtype=np.uint8)
        if target_hole_masks is not None and tgt in target_hole_masks:
            target_hole = (target_hole_masks[tgt] > 0).astype(np.uint8)
            if target_hole.shape != coarse.shape:
                target_hole = cv2.resize(target_hole, (coarse.shape[1], coarse.shape[0]), interpolation=cv2.INTER_NEAREST)
                target_hole = (target_hole > 0).astype(np.uint8)

        # Conservative core: missing-depth region plus dark local core near missing depth.
        # Missing depth alone can also appear on leaked target-prior tails, so gate it
        # by the local geometric seed or a nearby target-hole prior.
        local_seed01 = (local_seed_masks[tgt] > 0).astype(np.uint8)
        target_near = cv2.dilate(target_hole.astype(np.uint8), _kernel(1), iterations=1)
        core_geometry_gate = ((local_seed01 > 0) | (target_near > 0)).astype(np.uint8)
        missing_core = ((depth_removed[tgt] <= 1e-6) & (core_geometry_gate > 0)).astype(np.uint8)
        missing_anchor = cv2.dilate(missing_core, _kernel(core_anchor_dilate), iterations=1)
        dark_local_core = (
            (gray < int(core_dark_threshold))
            & (local_seed01 > 0)
            & (missing_anchor > 0)
        ).astype(np.uint8)
        core_seed = ((missing_core > 0) | (dark_local_core > 0)).astype(np.uint8)
        core_seed = cv2.morphologyEx(core_seed, cv2.MORPH_CLOSE, _kernel(1))
        if core_open > 0:
            core_seed = cv2.morphologyEx(core_seed, cv2.MORPH_OPEN, _kernel(core_open))
        core_keep = cv2.dilate(core_seed, _kernel(core_dilate), iterations=1)
        core_keep = (core_keep > 0).astype(np.uint8)

        # Remove disconnected thin cracks by anchoring core components to missing-depth neighborhood.
        if int(missing_core.sum()) > 0 and int(core_keep.sum()) > 0:
            num_labels, labels, _, _ = cv2.connectedComponentsWithStats(core_keep.astype(np.uint8), connectivity=8)
            core_keep_anchored = np.zeros_like(core_keep, dtype=np.uint8)
            anchored_any = False
            for comp_id in range(1, num_labels):
                comp = labels == comp_id
                if np.any(missing_anchor[comp] > 0):
                    core_keep_anchored[comp] = 1
                    anchored_any = True
            if anchored_any:
                core_keep = core_keep_anchored

        support = np.zeros_like(coarse, dtype=np.float32)
        tgt_depth = depth_removed[tgt]

        for src in frame_ids:
            if src == tgt:
                continue
            src_bg = ((coarse_masks[src] == 0) & (depth_removed[src] > 1e-6)).astype(np.uint8)
            support += _project_background_support(
                src_bg_mask01=src_bg,
                src_depth=depth_removed[src],
                src_cam=cameras[src],
                tgt_depth=tgt_depth,
                tgt_cam=cameras[tgt],
                depth_tolerance=depth_tolerance,
                sample_stride=sample_stride,
            )

        # Let support verify the hole prior: true holes should stay low-support,
        # while leaked target-prior/background regions often have high support.
        low_support_threshold = min(float(non_core_support_threshold) * 0.5, float(visibility_threshold) * 0.25)
        low_support_threshold = max(0.25, float(low_support_threshold))
        support_low = (support <= low_support_threshold) & (coarse > 0)
        hard_core_seed = ((missing_core > 0) | (dark_local_core > 0)).astype(np.uint8)
        hard_core_anchor = cv2.dilate(hard_core_seed, _kernel(core_anchor_dilate), iterations=1)
        support_verified_target = (
            (target_hole > 0)
            & support_low
            & (hard_core_anchor > 0)
        ).astype(np.uint8)
        support_verified_target = _remove_small_components(
            support_verified_target,
            max(8, int(min_component_area) // 4),
        )
        support_verified_seed = ((hard_core_seed > 0) | (support_verified_target > 0)).astype(np.uint8)
        support_verified_seed = (support_verified_seed > 0) & (coarse > 0)

        nbs_core = support_verified_seed.astype(np.uint8)
        if int(nbs_core.sum()) <= 0:
            nbs_core = ((missing_core > 0) | ((target_hole > 0) & support_low)).astype(np.uint8)
        if int(nbs_core.sum()) <= 0 and int(target_hole.sum()) > 0:
            nbs_core = (target_hole > 0).astype(np.uint8)

        np.save(os.path.join(scores_dir, f"support_map_{tgt}.npy"), support.astype(np.float32))
        np.save(os.path.join(scores_dir, f"nbs_core_{tgt}.npy"), nbs_core.astype(np.uint8))

        core_seed = support_verified_seed.astype(np.uint8)
        core_seed = cv2.morphologyEx(core_seed, cv2.MORPH_CLOSE, _kernel(1))
        if core_open > 0:
            core_seed = cv2.morphologyEx(core_seed, cv2.MORPH_OPEN, _kernel(core_open))
        core_keep = cv2.dilate(core_seed, _kernel(core_dilate), iterations=1)
        core_keep = (core_keep > 0).astype(np.uint8)

        if int(missing_core.sum()) > 0 and int(core_keep.sum()) > 0:
            num_labels, labels, _, _ = cv2.connectedComponentsWithStats(core_keep.astype(np.uint8), connectivity=8)
            core_keep_anchored = np.zeros_like(core_keep, dtype=np.uint8)
            anchored_any = False
            for comp_id in range(1, num_labels):
                comp = labels == comp_id
                if np.any(hard_core_anchor[comp] > 0):
                    core_keep_anchored[comp] = 1
                    anchored_any = True
            if anchored_any:
                core_keep = core_keep_anchored

        remove_bg = support >= float(visibility_threshold)
        refined = (coarse > 0) & (~remove_bg)

        # Keep only conservative hole core; do not preserve full local seed.
        refined = refined | (core_keep > 0)
        refined = refined & (coarse > 0)
        refined = refined.astype(np.uint8)

        # Aggressive cleanup for non-core area if it is explainable by other views.
        non_core = (refined > 0) & (core_keep == 0)
        non_core_remove = support >= float(non_core_support_threshold)
        refined[non_core & non_core_remove] = 0
        refined_pre_component = (refined > 0).astype(np.uint8)
        cv2.imwrite(
            os.path.join(pre_component_dir, f"{tgt}.png"),
            (refined_pre_component * 255).astype(np.uint8),
        )
        pre_component_end = time.perf_counter()
        pre_component_stage_b_time += pre_component_end - frame_refine_start

        refined, support_component_removed, support_component_removed_pixels = _prune_high_support_non_core_components(
            mask01=refined,
            support=support,
            core_keep=core_keep,
            high_threshold=non_core_support_threshold,
            min_component_area=min_component_area,
            min_high_ratio=0.45,
        )
        if support_component_removed > 0:
            warnings.append(
                f"{tgt}: support-component prune components={support_component_removed}, "
                f"pixels={support_component_removed_pixels}"
            )

        core_area = int(core_keep.sum())
        core_ratio = float(core_area) / float(max(1, coarse_area))
        core_reliable = (core_area >= max(64, int(min_component_area))) and (core_ratio >= 0.0025)

        # Keep only components connected to core when core exists.
        if int(core_keep.sum()) > 0 and int(refined.sum()) > 0 and core_reliable:
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(refined.astype(np.uint8), connectivity=8)
            keep = np.zeros_like(refined, dtype=np.uint8)
            kept_any = False
            for comp_id in range(1, num_labels):
                comp = (labels == comp_id)
                if np.any(core_keep[comp] > 0):
                    keep[comp] = 1
                    kept_any = True
            if kept_any:
                refined = keep
        elif int(core_keep.sum()) > 0 and int(refined.sum()) > 0 and (not core_reliable):
            warnings.append(
                f"{tgt}: core too small for connectivity gating (core_area={core_area}, ratio={core_ratio:.4f})"
            )

        # If core is unreliable, prefer components with weaker background support.
        if (not core_reliable) and int(refined.sum()) > 0:
            refined, pruned_count = _prune_high_support_components(
                mask01=refined,
                support=support,
                core_keep=core_keep,
                local_seed01=local_seed_masks[tgt],
                min_component_area=min_component_area,
                visibility_threshold=visibility_threshold,
                max_keep_components=4,
            )
            if pruned_count > 0:
                warnings.append(f"{tgt}: support-pruned components={pruned_count}")

        cc_before = _component_count(refined)

        scatter_guard = (cc_before > 400) and (float(int(refined.sum())) / float(max(1, coarse_area)) > 0.25)
        if scatter_guard:
            warnings.append(f"{tgt}: scatter guard active (cc_before={cc_before}), skip close/fill")

        if morph_open > 0:
            refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, _kernel(morph_open))
        if (not scatter_guard) and morph_close > 0:
            refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, _kernel(morph_close))

        if not scatter_guard:
            refined = _fill_holes(refined)
            comp_min_area = int(min_component_area)
        else:
            comp_min_area = max(int(min_component_area), 128)

        refined = _remove_small_components(refined, comp_min_area)
        refined = (refined > 0).astype(np.uint8)

        # Refine is a shrink step; force subset relation and re-protect core.
        refined = (refined > 0) & (coarse > 0)
        refined = refined | ((core_keep > 0) & (coarse > 0))
        refined = refined.astype(np.uint8)

        # Remove seam-like leaked components: small, thin and sparse components not tied to core.
        if int(refined.sum()) > 0:
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(refined.astype(np.uint8), connectivity=8)
            filtered = refined.copy().astype(np.uint8)
            for comp_id in range(1, num_labels):
                area = int(stats[comp_id, cv2.CC_STAT_AREA])
                x = int(stats[comp_id, cv2.CC_STAT_LEFT])
                y = int(stats[comp_id, cv2.CC_STAT_TOP])
                w = int(stats[comp_id, cv2.CC_STAT_WIDTH])
                h = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
                if w <= 0 or h <= 0:
                    continue

                comp = labels == comp_id
                overlap_core = np.any(core_keep[comp] > 0)
                aspect = float(min(w, h)) / float(max(w, h))
                fill = float(area) / float(max(1, w * h))

                if (not overlap_core) and area <= int(leak_max_area) and aspect < float(leak_aspect_threshold) and fill < float(leak_fill_threshold):
                    filtered[comp] = 0
                    warnings.append(
                        f"{tgt}: removed leaked component area={area}, aspect={aspect:.3f}, fill={fill:.3f}"
                    )

            refined = filtered

        (
            refined,
            support_group_removed,
            support_group_removed_pixels,
            support_group_recovered,
            support_group_recovered_pixels,
            support_group_rows,
        ) = _prune_support_group_outliers(
            mask01=refined,
            coarse01=coarse,
            support=support,
            core_keep=core_keep,
            target_hole=target_hole,
            local_seed01=local_seed_masks[tgt],
            low_threshold=low_support_threshold,
            high_threshold=non_core_support_threshold,
            min_component_area=min_component_area,
            target_component_floor=target_component_floor,
        )
        for component_row in support_group_rows:
            row = {"frame_id": tgt}
            row.update(component_row)
            component_support_rows.append(row)
        if support_group_removed > 0:
            warnings.append(
                f"{tgt}: support-group prune components={support_group_removed}, "
                f"pixels={support_group_removed_pixels}"
            )
        if support_group_recovered > 0:
            warnings.append(
                f"{tgt}: support-group recovered components={support_group_recovered}, "
                f"pixels={support_group_recovered_pixels}, target_floor={int(target_component_floor)}"
            )

        # If refined is much larger than target prior, keep components anchored to target/core.
        target_area = int(np.sum(target_hole > 0))
        refined_area_now = int(np.sum(refined > 0))
        target_ratio = max(1.0, float(target_anchor_ratio))
        if target_area > 64 and refined_area_now > int(target_area * target_ratio):
            target_anchor = cv2.dilate(target_hole.astype(np.uint8), _kernel(2), iterations=1)
            target_anchor = ((target_anchor > 0) | (core_keep > 0)).astype(np.uint8)
            anchored = _keep_components_touching(refined, target_anchor)
            anchored_area = int(np.sum(anchored > 0))
            if anchored_area > 0 and anchored_area < refined_area_now:
                warnings.append(
                    f"{tgt}: target-anchor prune ({refined_area_now}->{anchored_area}, target_area={target_area})"
                )
                refined = anchored

        # Secondary guard: when refined is still too broad, trust local geometric seed anchor.
        local_anchor = cv2.dilate((local_seed_masks[tgt] > 0).astype(np.uint8), _kernel(1), iterations=1)
        local_anchor = ((local_anchor > 0) | (core_keep > 0)).astype(np.uint8)
        local_anchor_area = int(np.sum(local_anchor > 0))
        refined_area_now = int(np.sum(refined > 0))
        local_ratio = max(1.0, float(local_anchor_ratio))
        if local_anchor_area > 64 and refined_area_now > int(local_anchor_area * local_ratio):
            anchored_local = _keep_components_touching(refined, local_anchor)
            anchored_local_area = int(np.sum(anchored_local > 0))
            if anchored_local_area > 0 and anchored_local_area < refined_area_now:
                warnings.append(
                    f"{tgt}: local-anchor prune ({refined_area_now}->{anchored_local_area}, local_anchor={local_anchor_area})"
                )
                refined = anchored_local

        refined, component_limit_removed, component_limit_removed_pixels = _limit_components_by_area(
            mask01=refined,
            max_components=max_final_components,
            protect_anchor01=core_keep,
        )
        if component_limit_removed > 0:
            warnings.append(
                f"{tgt}: component-limit prune components={component_limit_removed}, "
                f"pixels={component_limit_removed_pixels}, max_components={int(max_final_components)}"
            )

        if int(refined.sum()) == 0:
            warnings.append(f"{tgt}: refined became empty, fallback to coarse")
            refined = coarse.copy()

        cc_after = _component_count(refined)
        pre_component_area = int(refined_pre_component.sum())
        pre_component_components = _component_count(refined_pre_component)
        refined_area = int(refined.sum())
        removed_pixels = int(max(0, coarse_area - refined_area))
        area_ratio = float(refined_area) / float(max(1, coarse_area))

        stats_rows.append(
            {
                "frame_id": tgt,
                "coarse_area": coarse_area,
                "pre_component_area": pre_component_area,
                "pre_component_components": pre_component_components,
                "refined_area": refined_area,
                "area_ratio": area_ratio,
                "removed_pixels": removed_pixels,
                "connected_components_before": cc_before,
                "connected_components_after": cc_after,
                "component_limit_removed": component_limit_removed,
                "component_limit_removed_pixels": component_limit_removed_pixels,
                "support_component_removed": support_component_removed,
                "support_component_removed_pixels": support_component_removed_pixels,
                "support_group_removed": support_group_removed,
                "support_group_removed_pixels": support_group_removed_pixels,
                "support_group_recovered": support_group_recovered,
                "support_group_recovered_pixels": support_group_recovered_pixels,
            }
        )

        refined_masks[tgt] = refined
        cv2.imwrite(os.path.join(refined_dir, f"{tgt}.png"), (refined * 255).astype(np.uint8))

        if save_debug:
            refined_overlay = overlay_mask(image_bgr, refined, color=(0, 200, 80), alpha=0.5)
            cv2.imwrite(os.path.join(overlays_dir, f"refined_overlay_{tgt}.png"), refined_overlay)

            cv2.imwrite(
                os.path.join(overlays_dir, f"coarse_vs_refined_{tgt}.png"),
                _coarse_vs_refined_vis(image_bgr, coarse, refined),
            )

            sup = support.copy()
            if sup.max() > 0:
                sup = sup / sup.max()
            sup_u8 = (sup * 255.0).astype(np.uint8)
            sup_vis = cv2.applyColorMap(sup_u8, cv2.COLORMAP_TURBO)
            cv2.imwrite(os.path.join(overlays_dir, f"refine_support_{tgt}.png"), sup_vis)

            bg_candidate = ((support > 0) & (coarse > 0)).astype(np.uint8)
            cv2.imwrite(
                os.path.join(overlays_dir, f"refine_bg_candidates_mask_{tgt}.png"),
                (bg_candidate * 255).astype(np.uint8),
            )
            bg_candidate_overlay = overlay_mask(image_bgr, bg_candidate, color=(255, 180, 0), alpha=0.45)
            cv2.imwrite(os.path.join(overlays_dir, f"refine_bg_candidates_{tgt}.png"), bg_candidate_overlay)

            core_overlay = overlay_mask(image_bgr, core_keep, color=(255, 120, 0), alpha=0.45)
            cv2.imwrite(os.path.join(overlays_dir, f"refine_core_{tgt}.png"), core_overlay)

            core_seed_overlay = overlay_mask(image_bgr, core_seed, color=(0, 120, 255), alpha=0.40)
            cv2.imwrite(os.path.join(overlays_dir, f"refine_core_seed_{tgt}.png"), core_seed_overlay)

            if int(np.sum(target_hole > 0)) > 0:
                target_hole_overlay = overlay_mask(image_bgr, target_hole, color=(220, 80, 220), alpha=0.35)
                cv2.imwrite(os.path.join(overlays_dir, f"refine_target_hole_{tgt}.png"), target_hole_overlay)

        component_control_time += time.perf_counter() - pre_component_end

    csv_path = os.path.join(scores_dir, "refine_stats.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_id",
                "coarse_area",
                "pre_component_area",
                "pre_component_components",
                "refined_area",
                "area_ratio",
                "removed_pixels",
                "connected_components_before",
                "connected_components_after",
                "component_limit_removed",
                "component_limit_removed_pixels",
                "support_component_removed",
                "support_component_removed_pixels",
                "support_group_removed",
                "support_group_removed_pixels",
                "support_group_recovered",
                "support_group_recovered_pixels",
            ],
        )
        writer.writeheader()
        for row in stats_rows:
            writer.writerow(row)

    component_csv_path = os.path.join(scores_dir, "refine_component_support_stats.csv")
    with open(component_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_id",
                "coarse_component_id",
                "refined_component_id",
                "coarse_group_size",
                "area",
                "bbox_x",
                "bbox_y",
                "bbox_w",
                "bbox_h",
                "median_support",
                "mean_support",
                "min_support",
                "max_support",
                "low_support_ratio",
                "high_support_ratio",
                "low_group_ref_ratio",
                "high_group_ref_ratio",
                "support_mean_cutoff",
                "core_touch",
                "target_hole_touch",
                "local_seed_touch",
                "support_group_action",
                "support_group_reason",
                "low_support_threshold",
                "high_support_threshold",
            ],
        )
        writer.writeheader()
        for row in component_support_rows:
            writer.writerow(row)

    with open(os.path.join(logs_dir, "refine_warnings.txt"), "w", encoding="utf-8") as f:
        for w in warnings:
            f.write(w + "\n")

    return {
        "refined_masks": refined_masks,
        "stats_rows": stats_rows,
        "component_support_rows": component_support_rows,
        "warnings": warnings,
        "timings": {
            "stage_b_pre_component_time": float(pre_component_stage_b_time),
            "component_control_time": float(component_control_time),
        },
    }


