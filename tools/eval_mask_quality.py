import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if float(den) > 0 else 0.0


def _load_mask(path: Path) -> np.ndarray:
    mask = Image.open(path).convert("L")
    return (np.array(mask) > 127).astype(np.uint8)


def _find_mask(mask_dir: Path, stem: str) -> Optional[Path]:
    for ext in [".png", ".jpg", ".jpeg", ".JPG"]:
        candidate = mask_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def _boundary(mask01: np.ndarray) -> np.ndarray:
    mask = (mask01 > 0).astype(np.uint8)
    if int(mask.sum()) <= 0:
        return np.zeros_like(mask, dtype=np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(mask, kernel, iterations=1)
    return ((mask > 0) & (eroded == 0)).astype(np.uint8)


def _boundary_f1(pred01: np.ndarray, gt01: np.ndarray, tolerance: int) -> Tuple[float, float, float]:
    pred_b = _boundary(pred01)
    gt_b = _boundary(gt01)
    pred_count = int(pred_b.sum())
    gt_count = int(gt_b.sum())
    if pred_count == 0 and gt_count == 0:
        return 1.0, 1.0, 1.0
    if pred_count == 0 or gt_count == 0:
        return 0.0, 0.0, 0.0

    pred_dist_to_gt = cv2.distanceTransform((1 - gt_b).astype(np.uint8), cv2.DIST_L2, 3)
    gt_dist_to_pred = cv2.distanceTransform((1 - pred_b).astype(np.uint8), cv2.DIST_L2, 3)
    tol = max(0, int(tolerance))

    boundary_precision = _safe_div(int((pred_dist_to_gt[pred_b > 0] <= tol).sum()), pred_count)
    boundary_recall = _safe_div(int((gt_dist_to_pred[gt_b > 0] <= tol).sum()), gt_count)
    boundary_f1 = _safe_div(2.0 * boundary_precision * boundary_recall, boundary_precision + boundary_recall)
    return boundary_precision, boundary_recall, boundary_f1


def _mask_metrics(pred01: np.ndarray, gt01: np.ndarray, boundary_tolerance: int) -> Dict[str, float]:
    pred = pred01.astype(bool)
    gt = gt01.astype(bool)

    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())
    pred_area = int(pred.sum())
    gt_area = int(gt.sum())
    union = int(np.logical_or(pred, gt).sum())

    boundary_precision, boundary_recall, boundary_f1 = _boundary_f1(
        pred01=pred01,
        gt01=gt01,
        tolerance=boundary_tolerance,
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "pred_area": pred_area,
        "gt_area": gt_area,
        "iou": _safe_div(tp, union),
        "dice": _safe_div(2.0 * tp, 2.0 * tp + fp + fn),
        "precision": _safe_div(tp, tp + fp),
        "recall": _safe_div(tp, tp + fn),
        "fp_over_gt": _safe_div(fp, gt_area),
        "fn_over_gt": _safe_div(fn, gt_area),
        "area_ratio": _safe_div(pred_area, gt_area),
        "abs_area_error_ratio": _safe_div(abs(pred_area - gt_area), gt_area),
        "boundary_precision": boundary_precision,
        "boundary_recall": boundary_recall,
        "boundary_f1": boundary_f1,
    }


def _mean(rows: List[Dict[str, object]], key: str) -> float:
    values = [float(row[key]) for row in rows if key in row]
    return float(np.mean(values)) if values else 0.0


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "scene",
        "frames",
        "mean_iou",
        "mean_dice",
        "mean_precision",
        "mean_recall",
        "mean_boundary_f1",
        "mean_area_ratio",
        "mean_fp_over_gt",
        "mean_fn_over_gt",
    ]
    with path.open("w", encoding="utf-8") as f:
        f.write("# AutoMask Final Mask vs Manual GT Mask\n\n")
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "|".join(["---"] * len(cols)) + "|\n")
        for row in rows:
            values = []
            for col in cols:
                value = row[col]
                if isinstance(value, float):
                    values.append(f"{value:.4f}")
                else:
                    values.append(str(value))
            f.write("| " + " | ".join(values) + " |\n")


def _write_paper_csv(path: Path, rows: List[Dict[str, object]], digits: int) -> None:
    cols = [
        ("scene", "Scene"),
        ("frames", "Frames"),
        ("mean_iou", "IoU"),
        ("mean_dice", "Dice"),
        ("mean_precision", "Precision"),
        ("mean_recall", "Recall"),
        ("mean_boundary_f1", "BoundaryF1"),
        ("mean_area_ratio", "AreaRatio"),
        ("mean_fp_over_gt", "FP_over_GT"),
        ("mean_fn_over_gt", "FN_over_GT"),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([header for _, header in cols])
        for row in rows:
            out = []
            for key, _ in cols:
                value = row[key]
                if isinstance(value, float):
                    out.append(f"{value:.{int(digits)}f}")
                else:
                    out.append(value)
            writer.writerow(out)


def _discover_scenes(model_root: Path, gt_root: Path, gt_subdir: str) -> List[str]:
    scenes = []
    if model_root.exists():
        for scene_dir in sorted(p for p in model_root.iterdir() if p.is_dir()):
            if (scene_dir / "auto_mask" / "final_masks").is_dir():
                scenes.append(scene_dir.name)
    if not scenes and gt_root.exists():
        for scene_dir in sorted(p for p in gt_root.iterdir() if p.is_dir()):
            if (scene_dir / gt_subdir).is_dir():
                scenes.append(scene_dir.name)
    return scenes


def evaluate_scene(
    scene: str,
    model_root: Path,
    gt_root: Path,
    pred_subdir: str,
    gt_subdir: str,
    boundary_tolerance: int,
    resize_pred_to_gt: bool,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    pred_dir = model_root / scene / pred_subdir
    gt_dir = gt_root / scene / gt_subdir
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"Predicted mask dir not found: {pred_dir}")
    if not gt_dir.is_dir():
        raise FileNotFoundError(f"GT mask dir not found: {gt_dir}")

    rows = []
    gt_files = sorted([p for p in gt_dir.iterdir() if p.suffix.lower() in [".png", ".jpg", ".jpeg"]])
    for gt_path in gt_files:
        pred_path = _find_mask(pred_dir, gt_path.stem)
        if pred_path is None:
            rows.append(
                {
                    "scene": scene,
                    "frame_id": gt_path.stem,
                    "gt_path": str(gt_path),
                    "pred_path": "",
                    "status": "missing_pred",
                }
            )
            continue

        gt = _load_mask(gt_path)
        pred = _load_mask(pred_path)
        resized = False
        if pred.shape != gt.shape:
            if not resize_pred_to_gt:
                raise RuntimeError(f"Shape mismatch for {scene}/{gt_path.stem}: pred={pred.shape}, gt={gt.shape}")
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
            pred = (pred > 0).astype(np.uint8)
            resized = True

        metrics = _mask_metrics(pred, gt, boundary_tolerance=boundary_tolerance)
        row = {
            "scene": scene,
            "frame_id": gt_path.stem,
            "gt_path": str(gt_path),
            "pred_path": str(pred_path),
            "status": "ok",
            "resized_pred_to_gt": int(resized),
            "width": int(gt.shape[1]),
            "height": int(gt.shape[0]),
        }
        row.update(metrics)
        rows.append(row)

    ok_rows = [row for row in rows if row.get("status") == "ok"]
    summary = {
        "scene": scene,
        "frames": len(ok_rows),
        "missing_pred": len([row for row in rows if row.get("status") == "missing_pred"]),
        "mean_iou": _mean(ok_rows, "iou"),
        "mean_dice": _mean(ok_rows, "dice"),
        "mean_precision": _mean(ok_rows, "precision"),
        "mean_recall": _mean(ok_rows, "recall"),
        "mean_boundary_f1": _mean(ok_rows, "boundary_f1"),
        "mean_area_ratio": _mean(ok_rows, "area_ratio"),
        "mean_fp_over_gt": _mean(ok_rows, "fp_over_gt"),
        "mean_fn_over_gt": _mean(ok_rows, "fn_over_gt"),
        "mean_abs_area_error_ratio": _mean(ok_rows, "abs_area_error_ratio"),
        "pred_dir": str(pred_dir),
        "gt_dir": str(gt_dir),
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AutoMask final masks against manual GT masks.")
    parser.add_argument("--model_root", type=Path, default=Path("output/inpaint360"))
    parser.add_argument("--gt_root", type=Path, default=Path("data/inpaint360"))
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--pred_subdir", type=str, default=os.path.join("auto_mask", "final_masks"))
    parser.add_argument("--gt_subdir", type=str, default="manual_gt_mask")
    parser.add_argument("--output_dir", type=Path, default=Path("output/inpaint360/mask_quality"))
    parser.add_argument("--boundary_tolerance", type=int, default=2)
    parser.add_argument("--paper_digits", type=int, default=4)
    parser.add_argument("--no_resize_pred_to_gt", action="store_true")
    args = parser.parse_args()

    scenes = args.scenes if args.scenes else _discover_scenes(args.model_root, args.gt_root, args.gt_subdir)
    if not scenes:
        raise RuntimeError("No scenes found. Pass --scenes or check --model_root/--gt_root.")

    all_rows = []
    summary_rows = []
    for scene in scenes:
        scene_rows, summary = evaluate_scene(
            scene=scene,
            model_root=args.model_root,
            gt_root=args.gt_root,
            pred_subdir=args.pred_subdir,
            gt_subdir=args.gt_subdir,
            boundary_tolerance=args.boundary_tolerance,
            resize_pred_to_gt=not args.no_resize_pred_to_gt,
        )
        all_rows.extend(scene_rows)
        summary_rows.append(summary)

    ok_rows = [row for row in all_rows if row.get("status") == "ok"]
    overall = {
        "scene": "overall",
        "frames": len(ok_rows),
        "missing_pred": len([row for row in all_rows if row.get("status") == "missing_pred"]),
        "mean_iou": _mean(ok_rows, "iou"),
        "mean_dice": _mean(ok_rows, "dice"),
        "mean_precision": _mean(ok_rows, "precision"),
        "mean_recall": _mean(ok_rows, "recall"),
        "mean_boundary_f1": _mean(ok_rows, "boundary_f1"),
        "mean_area_ratio": _mean(ok_rows, "area_ratio"),
        "mean_fp_over_gt": _mean(ok_rows, "fp_over_gt"),
        "mean_fn_over_gt": _mean(ok_rows, "fn_over_gt"),
        "mean_abs_area_error_ratio": _mean(ok_rows, "abs_area_error_ratio"),
        "pred_dir": "",
        "gt_dir": "",
    }
    summary_rows.append(overall)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "mask_quality_per_frame.csv", all_rows)
    _write_csv(args.output_dir / "mask_quality_summary.csv", summary_rows)
    _write_paper_csv(args.output_dir / "mask_quality_paper_table.csv", summary_rows, args.paper_digits)
    _write_markdown(args.output_dir / "mask_quality_table.md", summary_rows)
    with (args.output_dir / "mask_quality_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"summary": summary_rows, "per_frame": all_rows}, f, indent=2)

    print(f"[eval_mask_quality] scenes={len(scenes)} frames={len(ok_rows)}")
    print(f"[eval_mask_quality] wrote: {args.output_dir / 'mask_quality_summary.csv'}")
    print(f"[eval_mask_quality] wrote: {args.output_dir / 'mask_quality_paper_table.csv'}")
    print(f"[eval_mask_quality] wrote: {args.output_dir / 'mask_quality_table.md'}")


if __name__ == "__main__":
    main()
