import argparse
import os
from typing import Dict, List

import cv2
import numpy as np

try:
    from tools.aura_coarse_mask import overlay_mask
except Exception:
    import sys

    _TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
    if _TOOLS_DIR not in sys.path:
        sys.path.append(_TOOLS_DIR)
    from aura_coarse_mask import overlay_mask


def _safe_read_image(path: str, shape_hw=None) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        if shape_hw is None:
            return np.zeros((512, 512, 3), dtype=np.uint8)
        return np.zeros((shape_hw[0], shape_hw[1], 3), dtype=np.uint8)
    return image


def _difference_vis(image_bgr: np.ndarray, coarse01: np.ndarray, refined01: np.ndarray) -> np.ndarray:
    out = image_bgr.copy()
    removed = (coarse01 > 0) & (refined01 == 0)
    kept = refined01 > 0

    removed_color = np.zeros_like(out)
    removed_color[:, :] = (0, 0, 255)
    kept_color = np.zeros_like(out)
    kept_color[:, :] = (0, 255, 0)

    out[removed] = cv2.addWeighted(out, 0.3, removed_color, 0.7, 0)[removed]
    out[kept] = cv2.addWeighted(out, 0.6, kept_color, 0.4, 0)[kept]
    return out


def _panel_4(original: np.ndarray, coarse_overlay: np.ndarray, refined_overlay: np.ndarray, diff_vis: np.ndarray) -> np.ndarray:
    return np.concatenate([original, coarse_overlay, refined_overlay, diff_vis], axis=1)


def _connected_components(mask01: np.ndarray) -> int:
    num_labels, _, _, _ = cv2.connectedComponentsWithStats(mask01.astype(np.uint8), connectivity=8)
    return max(0, int(num_labels - 1))


def _focus_hint(trace_row: Dict[str, object]) -> str:
    final_ratio = float(trace_row.get("final_area_ratio", -1.0))
    bridge = int(trace_row.get("bridge_cut_applied", 0))
    far = int(trace_row.get("far_tail_trim_applied", 0))
    recover_accept = int(trace_row.get("recover_accept", 0))
    recover_add_ratio = float(trace_row.get("recover_add_ratio", 0.0))
    recover_triggered = int(trace_row.get("recover_triggered", 0))
    bridge_growth = float(trace_row.get("bridge_growth", -1.0))
    far_growth = float(trace_row.get("far_growth", -1.0))

    if final_ratio > 0.72 and bridge == 0 and far == 0 and max(bridge_growth, far_growth) > 2.0:
        return "pre-recover leak guards not firing"
    if final_ratio > 0.72 and far == 1 and int(trace_row.get("far_trim_removed", 0)) < 400:
        return "far-tail trim too weak"
    if recover_accept == 1 and recover_add_ratio > 0.22:
        return "recover dominates, tighten recover budget"
    if final_ratio < 0.45 and recover_triggered == 0:
        return "underfill without recover, loosen recover trigger"
    if final_ratio < 0.45 and recover_accept == 1 and recover_add_ratio < 0.05:
        return "recover triggered but ineffective"
    return "no dominant failure pattern"


def generate_debug_panels_and_report(
    frame_ids: List[str],
    removed_render_dir: str,
    coarse_masks: Dict[str, np.ndarray],
    refined_masks: Dict[str, np.ndarray],
    final_masks: Dict[str, np.ndarray],
    stats_rows: List[Dict[str, object]],
    auto_mask_root: str,
    trace_rows: List[Dict[str, object]] = None,
    top_k: int = 10,
) -> None:
    overlays_dir = os.path.join(auto_mask_root, "overlays")
    logs_dir = os.path.join(auto_mask_root, "logs")
    os.makedirs(overlays_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    rows_by_id = {str(r["frame_id"]): r for r in stats_rows}
    trace_by_id = {}
    if trace_rows is not None:
        trace_by_id = {str(r["frame_id"]): r for r in trace_rows}
    anomalies = []

    for fid in frame_ids:
        coarse = (coarse_masks[fid] > 0).astype(np.uint8)
        refined = (refined_masks[fid] > 0).astype(np.uint8)
        final = (final_masks[fid] > 0).astype(np.uint8)

        coarse_area = int(coarse.sum())
        refined_area = int(refined.sum())
        final_area = int(final.sum())

        shape_hw = coarse.shape
        original = _safe_read_image(os.path.join(removed_render_dir, f"{fid}.png"), shape_hw=shape_hw)

        coarse_overlay = overlay_mask(original, coarse, color=(0, 150, 255), alpha=0.45)
        refined_overlay = overlay_mask(original, refined, color=(0, 255, 100), alpha=0.45)
        diff_vis = _difference_vis(original, coarse, refined)

        panel = _panel_4(original, coarse_overlay, refined_overlay, diff_vis)
        cv2.imwrite(os.path.join(overlays_dir, f"debug_panel_{fid}.png"), panel)

        empty_mask = final_area == 0
        refined_gt_coarse = refined_area > int(coarse_area * 1.05)
        multi_frag = _connected_components(final) > 4

        ratio = float(refined_area) / float(max(1, coarse_area))
        abrupt_drop = ratio < 0.08

        score = 0
        score += int(empty_mask) * 100
        score += int(refined_gt_coarse) * 30
        score += int(multi_frag) * 10
        score += int(abrupt_drop) * 15

        anomalies.append(
            {
                "frame_id": fid,
                "score": score,
                "coarse_area": coarse_area,
                "refined_area": refined_area,
                "final_area": final_area,
                "ratio": ratio,
                "empty_mask": empty_mask,
                "refined_gt_coarse": refined_gt_coarse,
                "multi_frag": multi_frag,
                "abrupt_drop": abrupt_drop,
            }
        )

        if fid in rows_by_id:
            rows_by_id[fid]["final_area"] = final_area
            rows_by_id[fid]["empty_mask"] = empty_mask
            rows_by_id[fid]["refined_gt_coarse"] = refined_gt_coarse
            rows_by_id[fid]["multi_frag"] = multi_frag
            rows_by_id[fid]["abrupt_drop"] = abrupt_drop

        if fid in trace_by_id and fid in rows_by_id:
            rows_by_id[fid]["focus_hint"] = _focus_hint(trace_by_id[fid])
            rows_by_id[fid]["trace_final_ratio"] = float(trace_by_id[fid].get("final_area_ratio", ratio))
            rows_by_id[fid]["trace_bridge_cut"] = int(trace_by_id[fid].get("bridge_cut_applied", 0))
            rows_by_id[fid]["trace_far_tail_trim"] = int(trace_by_id[fid].get("far_tail_trim_applied", 0))
            rows_by_id[fid]["trace_recover_accept"] = int(trace_by_id[fid].get("recover_accept", 0))
            rows_by_id[fid]["trace_recover_add_ratio"] = float(trace_by_id[fid].get("recover_add_ratio", 0.0))

    anomalies_sorted = sorted(anomalies, key=lambda x: x["score"], reverse=True)

    report_path = os.path.join(logs_dir, "auto_mask_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Auto Mask Debug Report\n\n")
        f.write("## Frame Summary\n\n")
        f.write("| frame_id | coarse_area | refined_area | final_area | area_ratio | empty_mask | refined>coarse*1.05 | multi_frag | abrupt_drop | bridge_cut | far_tail_trim | recover_accept | recover_add_ratio | focus_hint |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n")

        for fid in frame_ids:
            row = rows_by_id.get(fid, {})
            coarse_area = int(row.get("coarse_area", 0))
            refined_area = int(row.get("refined_area", 0))
            final_area = int(row.get("final_area", 0))
            area_ratio = float(row.get("area_ratio", 0.0))
            empty_mask = bool(row.get("empty_mask", False))
            refined_gt = bool(row.get("refined_gt_coarse", False))
            multi_frag = bool(row.get("multi_frag", False))
            abrupt_drop = bool(row.get("abrupt_drop", False))
            bridge_cut = int(row.get("trace_bridge_cut", 0))
            far_tail_trim = int(row.get("trace_far_tail_trim", 0))
            recover_accept = int(row.get("trace_recover_accept", 0))
            recover_add_ratio = float(row.get("trace_recover_add_ratio", 0.0))
            focus_hint = str(row.get("focus_hint", "trace missing"))

            f.write(
                f"| {fid} | {coarse_area} | {refined_area} | {final_area} | {area_ratio:.4f} | {int(empty_mask)} | {int(refined_gt)} | {int(multi_frag)} | {int(abrupt_drop)} | {bridge_cut} | {far_tail_trim} | {recover_accept} | {recover_add_ratio:.4f} | {focus_hint} |\n"
            )

        f.write("\n## Top-K Anomalous Frames\n\n")
        f.write(f"Top-K = {int(top_k)}\n\n")
        f.write("| rank | frame_id | score | coarse_area | refined_area | final_area | ratio | empty_mask | refined_gt_coarse | multi_frag | abrupt_drop |\n")
        f.write("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")

        for rank, item in enumerate(anomalies_sorted[: int(top_k)], start=1):
            f.write(
                f"| {rank} | {item['frame_id']} | {item['score']} | {item['coarse_area']} | {item['refined_area']} | {item['final_area']} | {item['ratio']:.4f} | {int(item['empty_mask'])} | {int(item['refined_gt_coarse'])} | {int(item['multi_frag'])} | {int(item['abrupt_drop'])} |\n"
            )

        if len(trace_by_id) > 0:
            f.write("\n## Refine Decision Trace (Key Fields)\n\n")
            f.write("| frame_id | final_area_ratio | bridge_growth | bridge_cut | far_growth | far_tail_trim | far_trim_removed | recover_triggered | recover_accept | recover_add_ratio | focus_hint |\n")
            f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n")
            for fid in frame_ids:
                tr = trace_by_id.get(fid)
                if tr is None:
                    continue
                focus_hint = _focus_hint(tr)
                f.write(
                    f"| {fid} | {float(tr.get('final_area_ratio', 0.0)):.4f} | {float(tr.get('bridge_growth', -1.0)):.3f} | {int(tr.get('bridge_cut_applied', 0))} | {float(tr.get('far_growth', -1.0)):.3f} | {int(tr.get('far_tail_trim_applied', 0))} | {int(tr.get('far_trim_removed', 0))} | {int(tr.get('recover_triggered', 0))} | {int(tr.get('recover_accept', 0))} | {float(tr.get('recover_add_ratio', 0.0)):.4f} | {focus_hint} |\n"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize auto-mask debug panels")
    parser.add_argument("--note", type=str, default="Use tools/auto_mask_pipeline.py to generate full report.")
    args = parser.parse_args()
    print(args.note)


if __name__ == "__main__":
    main()
