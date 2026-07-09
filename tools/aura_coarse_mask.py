import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np

try:
    from gaussian_splatting.read_write_model import read_model, qvec2rotmat
    from utils.pose_utils import generate_ellipse_path
    from utils.graphics_utils import focal2fov, fov2focal
except Exception:
    import sys

    _TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
    _ROOT_DIR = os.path.dirname(_TOOLS_DIR)
    if _ROOT_DIR not in sys.path:
        sys.path.append(_ROOT_DIR)
    from gaussian_splatting.read_write_model import read_model, qvec2rotmat
    from utils.pose_utils import generate_ellipse_path
    from utils.graphics_utils import focal2fov, fov2focal


@dataclass
class VirtualCamera:
    frame_id: str
    width: int
    height: int
    K: np.ndarray
    w2c: np.ndarray
    c2w: np.ndarray


class _PathView:
    def __init__(self, R: np.ndarray, T: np.ndarray, fovx: float, fovy: float):
        self.R = R
        self.T = T
        self.FoVx = fovx
        self.FoVy = fovy
        self.trans = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.scale = 1.0


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _list_frame_ids(depth_dir: str) -> List[str]:
    if not os.path.isdir(depth_dir):
        raise FileNotFoundError(f"Depth directory not found: {depth_dir}")
    frame_ids = sorted([os.path.splitext(f)[0] for f in os.listdir(depth_dir) if f.endswith('.npy')])
    if not frame_ids:
        raise RuntimeError(f"No depth npy files found in: {depth_dir}")
    return frame_ids


def _load_depth(depth_path: str) -> np.ndarray:
    if not os.path.isfile(depth_path):
        raise FileNotFoundError(f"Depth file missing: {depth_path}")
    depth = np.load(depth_path)
    if depth.ndim != 2:
        raise RuntimeError(f"Depth must be HxW, got shape {depth.shape} at {depth_path}")
    if not np.isfinite(depth).all():
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    return depth.astype(np.float32)


def _depth_difference_vis(depth_full: np.ndarray, depth_removed: np.ndarray) -> np.ndarray:
    valid = depth_full > 1e-6
    diff = np.abs(depth_full - depth_removed).astype(np.float32)
    diff[~valid] = 0.0

    positive = diff[diff > 0.0]
    if positive.size == 0:
        diff_u8 = np.zeros_like(diff, dtype=np.uint8)
    else:
        clip_max = float(np.percentile(positive, 99.0))
        if clip_max <= 1e-8:
            clip_max = float(np.max(positive))
        if clip_max <= 1e-8:
            diff_u8 = np.zeros_like(diff, dtype=np.uint8)
        else:
            diff_norm = np.clip(diff / clip_max, 0.0, 1.0)
            diff_u8 = (diff_norm * 255.0).astype(np.uint8)

    vis = cv2.applyColorMap(diff_u8, cv2.COLORMAP_TURBO)
    vis[~valid] = 0
    return vis


def _heatmap_vis(values: np.ndarray) -> np.ndarray:
    vals = values.astype(np.float32)
    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    positive = vals[vals > 0.0]
    if positive.size == 0:
        vals_u8 = np.zeros_like(vals, dtype=np.uint8)
    else:
        vmax = float(np.percentile(positive, 99.0))
        if vmax <= 1e-8:
            vmax = float(np.max(positive))
        if vmax <= 1e-8:
            vals_u8 = np.zeros_like(vals, dtype=np.uint8)
        else:
            vals_u8 = (np.clip(vals / vmax, 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.applyColorMap(vals_u8, cv2.COLORMAP_TURBO)


def _load_gray(image_path: str, shape_hw: Tuple[int, int]) -> np.ndarray:
    if not os.path.isfile(image_path):
        return np.zeros(shape_hw, dtype=np.uint8)
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return np.zeros(shape_hw, dtype=np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _binary(mask: np.ndarray) -> np.ndarray:
    return (mask > 0).astype(np.uint8)


def _kernel(radius: int) -> np.ndarray:
    if radius <= 0:
        return np.ones((1, 1), dtype=np.uint8)
    k = radius * 2 + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _fill_holes(mask01: np.ndarray) -> np.ndarray:
    mask_u8 = ((mask01 > 0).astype(np.uint8) * 255)
    if int(np.sum(mask_u8 > 0)) <= 0:
        return np.zeros_like(mask01, dtype=np.uint8)

    # Pad with guaranteed background so flood-fill always starts from true exterior.
    padded = cv2.copyMakeBorder(mask_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    h, w = padded.shape
    flood = padded.copy()
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)

    holes = cv2.bitwise_not(flood)
    filled = cv2.bitwise_or(padded, holes)
    filled = filled[1:-1, 1:-1]
    return (filled > 127).astype(np.uint8)


def _remove_small_components(mask01: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0:
        return mask01
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask01.astype(np.uint8), connectivity=8)
    cleaned = np.zeros_like(mask01, dtype=np.uint8)
    kept = 0
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= min_area:
            cleaned[labels == i] = 1
            kept += 1

    if kept == 0 and num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cleaned[labels == largest] = 1
    return cleaned


def _keep_components_touching(mask01: np.ndarray, anchor01: np.ndarray) -> np.ndarray:
    mask = (mask01 > 0).astype(np.uint8)
    anchor = (anchor01 > 0).astype(np.uint8)
    if int(np.sum(mask)) <= 0:
        return mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = np.zeros_like(mask, dtype=np.uint8)
    kept_any = False
    for comp_id in range(1, num_labels):
        comp = labels == comp_id
        if np.any(anchor[comp] > 0):
            out[comp] = 1
            kept_any = True

    if (not kept_any) and num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        out[labels == largest] = 1

    out[anchor > 0] = 1
    return out.astype(np.uint8)


def _load_target_object_seed(mask_path: str, shape_hw: Tuple[int, int], target_ids: List[int]) -> np.ndarray:
    if len(target_ids) <= 0 or (not os.path.isfile(mask_path)):
        return np.zeros(shape_hw, dtype=np.uint8)

    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        return np.zeros(shape_hw, dtype=np.uint8)

    if mask.ndim == 3:
        mask = mask[:, :, 0]

    if mask.shape != shape_hw:
        mask = cv2.resize(mask, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)

    tar = np.isin(mask.astype(np.int32), np.array(target_ids, dtype=np.int32))
    return tar.astype(np.uint8)


def _filter_target_seed_by_geometry(
    target_seed01: np.ndarray,
    depth_diff_seed01: np.ndarray,
    missing_seed01: np.ndarray,
    keep_topk: int,
) -> np.ndarray:
    target = (target_seed01 > 0).astype(np.uint8)
    if int(np.sum(target)) <= 0:
        return target

    geom = ((depth_diff_seed01 > 0) | (missing_seed01 > 0))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(target.astype(np.uint8), connectivity=8)
    if num_labels <= 2:
        return target

    comps = []
    for comp_id in range(1, num_labels):
        comp = labels == comp_id
        area = int(stats[comp_id, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        diff_ratio = float(np.mean((depth_diff_seed01 > 0)[comp]))
        miss_ratio = float(np.mean((missing_seed01 > 0)[comp]))
        geom_ratio = float(np.mean(geom[comp]))
        score = 2.4 * miss_ratio + 1.8 * diff_ratio + 0.8 * geom_ratio
        comps.append((comp_id, area, score, geom_ratio))

    if len(comps) <= 1:
        return target

    comps = sorted(comps, key=lambda x: (-x[2], -x[1]))
    best_score = float(comps[0][2])
    keep_n = max(1, int(keep_topk))
    keep_ids = set()
    for i, (comp_id, _, score, geom_ratio) in enumerate(comps):
        if i < keep_n:
            keep_ids.add(int(comp_id))
            continue
        if score >= max(best_score * 0.55, 0.03) and geom_ratio >= 0.015:
            keep_ids.add(int(comp_id))

    if len(keep_ids) == 0:
        keep_ids.add(int(comps[0][0]))

    out = np.zeros_like(target, dtype=np.uint8)
    for comp_id in keep_ids:
        out[labels == comp_id] = 1
    return out


def overlay_mask(image_bgr: np.ndarray, mask01: np.ndarray, color: Tuple[int, int, int] = (0, 0, 255), alpha: float = 0.45) -> np.ndarray:
    if image_bgr is None:
        raise RuntimeError("overlay_mask got None image")
    out = image_bgr.copy()
    color_layer = np.zeros_like(out, dtype=np.uint8)
    color_layer[:, :] = np.array(color, dtype=np.uint8)
    idx = mask01.astype(bool)
    out[idx] = cv2.addWeighted(out, 1.0 - alpha, color_layer, alpha, 0)[idx]
    return out


def _camera_params_from_colmap(cam) -> Tuple[float, float, float, float, int, int]:
    model = cam.model.upper()
    params = cam.params
    if model == "SIMPLE_PINHOLE":
        fx = float(params[0])
        fy = float(params[0])
        cx = float(params[1])
        cy = float(params[2])
    elif model == "PINHOLE":
        fx = float(params[0])
        fy = float(params[1])
        cx = float(params[2])
        cy = float(params[3])
    else:
        # Conservative fallback for unsupported camera models.
        fx = float(params[0])
        fy = float(params[1] if len(params) > 1 else params[0])
        cx = float(params[2] if len(params) > 2 else (cam.width * 0.5))
        cy = float(params[3] if len(params) > 3 else (cam.height * 0.5))
    return fx, fy, cx, cy, int(cam.width), int(cam.height)


def build_virtual_cameras(
    source_path: str,
    frame_ids: List[str],
    circle_radius: float = 1.0,
    render_width: int = None,
    render_height: int = None,
) -> Dict[str, VirtualCamera]:
    sparse_dir = os.path.join(source_path, "sparse", "0")
    if not os.path.isdir(sparse_dir):
        raise FileNotFoundError(f"COLMAP sparse model not found: {sparse_dir}")

    model = read_model(sparse_dir)
    if model is None:
        raise RuntimeError(f"Unable to read COLMAP model from: {sparse_dir}")
    cameras, images, _ = model
    if not images:
        raise RuntimeError("No COLMAP images found.")

    entries = []
    for img in images.values():
        image_name = str(img.name)
        stem = os.path.splitext(os.path.basename(image_name))[0].lower()
        if "test" in stem:
            continue
        cam = cameras[img.camera_id]
        fx, fy, cx, cy, width, height = _camera_params_from_colmap(cam)
        fovx = focal2fov(fx, width)
        fovy = focal2fov(fy, height)
        R_c2w = qvec2rotmat(img.qvec).T
        T_w2c = np.array(img.tvec, dtype=np.float32)
        entries.append((stem, _PathView(R_c2w, T_w2c, fovx, fovy), fx, fy, cx, cy, width, height))

    if not entries:
        raise RuntimeError("No train views found in COLMAP model.")

    entries.sort(key=lambda x: x[0])
    path_views = [e[1] for e in entries]
    n_frames = len(frame_ids)
    poses = generate_ellipse_path(path_views, n_frames=n_frames, is_circle=True, circle_radius=float(circle_radius))

    # Official virtual rendering reuses first train camera intrinsics for all virtual frames.
    _, _, _, _, _, _, base_width, base_height = entries[0]
    width = int(render_width) if render_width is not None else int(base_width)
    height = int(render_height) if render_height is not None else int(base_height)
    fovx = entries[0][1].FoVx
    fovy = entries[0][1].FoVy
    fx = float(fov2focal(fovx, width))
    fy = float(fov2focal(fovy, height))
    cx = width * 0.5
    cy = height * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

    cams: Dict[str, VirtualCamera] = {}
    for idx, frame_id in enumerate(frame_ids):
        pose = poses[idx]
        R_c2w = pose[:3, :3].T.astype(np.float32)
        T_w2c = pose[:3, 3].astype(np.float32)

        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = R_c2w.T
        w2c[:3, 3] = T_w2c
        c2w = np.linalg.inv(w2c).astype(np.float32)

        cams[frame_id] = VirtualCamera(
            frame_id=frame_id,
            width=width,
            height=height,
            K=K.copy(),
            w2c=w2c,
            c2w=c2w,
        )
    return cams


def _project_mask_votes(
    source_mask01: np.ndarray,
    source_depth: np.ndarray,
    src_cam: VirtualCamera,
    tgt_cam: VirtualCamera,
    sample_stride: int,
) -> np.ndarray:
    h, w = source_mask01.shape
    ys, xs = np.where(source_mask01 > 0)
    if ys.size == 0:
        return np.zeros((tgt_cam.height, tgt_cam.width), dtype=np.float32)

    step = max(1, int(sample_stride))
    ys = ys[::step]
    xs = xs[::step]
    z = source_depth[ys, xs]
    valid_z = z > 1e-6
    if not np.any(valid_z):
        return np.zeros((tgt_cam.height, tgt_cam.width), dtype=np.float32)

    ys = ys[valid_z]
    xs = xs[valid_z]
    z = z[valid_z]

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
    valid_t = zt > 1e-6
    if not np.any(valid_t):
        return np.zeros((tgt_cam.height, tgt_cam.width), dtype=np.float32)

    pts_t_cam = pts_t_cam[valid_t]
    zt = zt[valid_t]

    fx_t, fy_t = tgt_cam.K[0, 0], tgt_cam.K[1, 1]
    cx_t, cy_t = tgt_cam.K[0, 2], tgt_cam.K[1, 2]
    u = np.round((pts_t_cam[:, 0] * fx_t / zt) + cx_t).astype(np.int32)
    v = np.round((pts_t_cam[:, 1] * fy_t / zt) + cy_t).astype(np.int32)

    inb = (u >= 0) & (u < tgt_cam.width) & (v >= 0) & (v < tgt_cam.height)
    if not np.any(inb):
        return np.zeros((tgt_cam.height, tgt_cam.width), dtype=np.float32)

    u = u[inb]
    v = v[inb]
    zt = zt[inb]

    lin = v.astype(np.int64) * int(tgt_cam.width) + u.astype(np.int64)
    order = np.lexsort((zt, lin))
    lin_sorted = lin[order]

    first = np.ones_like(lin_sorted, dtype=bool)
    first[1:] = lin_sorted[1:] != lin_sorted[:-1]
    chosen_lin = lin_sorted[first]

    votes = np.zeros((tgt_cam.height, tgt_cam.width), dtype=np.float32)
    votes.ravel()[chosen_lin] = 1.0
    return votes


def _compute_local_seed(
    depth_full: np.ndarray,
    depth_removed: np.ndarray,
    gray_removed: np.ndarray,
    target_object_seed: np.ndarray,
    target_keep_topk: int,
    dark_threshold: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    eps = 1e-6
    depth_diff = np.abs(depth_full - depth_removed)
    depth_diff_seed = (depth_diff > 1e-4) & (depth_full > eps)
    missing_seed = (depth_removed <= eps) & (depth_full > eps)
    dark_seed = (gray_removed < int(dark_threshold))

    target_seed = _filter_target_seed_by_geometry(
        target_seed01=(target_object_seed > 0).astype(np.uint8),
        depth_diff_seed01=depth_diff_seed.astype(np.uint8),
        missing_seed01=missing_seed.astype(np.uint8),
        keep_topk=target_keep_topk,
    ).astype(bool)

    geom_base = depth_diff_seed | missing_seed
    dark_guard = dark_seed & cv2.dilate(geom_base.astype(np.uint8), _kernel(3)).astype(bool)
    local_seed = geom_base | dark_guard
    target_hole_seed = target_seed & (
        missing_seed
        | cv2.dilate(depth_diff_seed.astype(np.uint8), _kernel(2)).astype(bool)
    )

    if int(np.sum(target_hole_seed)) > 0:
        target_hole_seed = _remove_small_components(target_hole_seed.astype(np.uint8), 32).astype(bool)

    return (
        local_seed.astype(np.uint8),
        target_seed.astype(np.uint8),
        target_hole_seed.astype(np.uint8),
    )


def run_coarse_mask_generation(
    source_path: str,
    model_path: str,
    iterations: int,
    auto_mask_root: str,
    aggregate_threshold: float,
    morph_open: int,
    morph_close: int,
    min_component_area: int,
    save_debug: bool,
    circle_radius: float,
    sample_stride: int = 2,
    dark_threshold: int = 22,
    target_ids: List[int] = None,
) -> Dict[str, object]:
    virtual_root = os.path.join(model_path, "virtual")
    full_depth_dir = os.path.join(virtual_root, f"ours_{iterations}", "depth")
    removed_root = os.path.join(virtual_root, "ours_object_removal", f"iteration_{iterations}")
    rem_depth_dir = os.path.join(removed_root, "depth")
    rem_render_dir = os.path.join(removed_root, "renders")

    for p in [full_depth_dir, rem_depth_dir, rem_render_dir]:
        if not os.path.isdir(p):
            raise FileNotFoundError(f"Required directory missing: {p}")

    coarse_dir = os.path.join(auto_mask_root, "coarse_masks")
    overlays_dir = os.path.join(auto_mask_root, "overlays")
    scores_dir = os.path.join(auto_mask_root, "scores")
    logs_dir = os.path.join(auto_mask_root, "logs")
    for p in [coarse_dir, overlays_dir, scores_dir, logs_dir]:
        _ensure_dir(p)

    frame_ids = _list_frame_ids(rem_depth_dir)
    target_id_list = [int(x) for x in (target_ids or [])]

    full_obj_dir = os.path.join(virtual_root, f"ours_{iterations}", "objects_pred")
    target_prior_available = len(target_id_list) > 0 and os.path.isdir(full_obj_dir)

    if len(target_id_list) > 0 and (not os.path.isdir(full_obj_dir)):
        with open(os.path.join(logs_dir, "target_prior_warning.txt"), "w", encoding="utf-8") as f:
            f.write(
                f"Target IDs are provided ({target_id_list}) but object prior directory is missing: {full_obj_dir}\n"
            )

    # Match virtual camera intrinsics/image size to rendered virtual depth resolution.
    sample_depth = _load_depth(os.path.join(rem_depth_dir, f"{frame_ids[0]}.npy"))
    sample_h, sample_w = sample_depth.shape
    cameras = build_virtual_cameras(
        source_path,
        frame_ids,
        circle_radius=circle_radius,
        render_width=sample_w,
        render_height=sample_h,
    )

    local_seed: Dict[str, np.ndarray] = {}
    target_object_seed: Dict[str, np.ndarray] = {}
    target_hole_seed: Dict[str, np.ndarray] = {}
    depth_full_all: Dict[str, np.ndarray] = {}
    depth_removed_all: Dict[str, np.ndarray] = {}
    prior_trim_warnings: List[str] = []
    target_keep_topk = max(1, int(len(target_id_list)))

    for fid in frame_ids:
        d_full = _load_depth(os.path.join(full_depth_dir, f"{fid}.npy"))
        d_rem = _load_depth(os.path.join(rem_depth_dir, f"{fid}.npy"))
        if d_full.shape != d_rem.shape:
            raise RuntimeError(f"Depth shape mismatch for frame {fid}: full={d_full.shape} removed={d_rem.shape}")

        gray = _load_gray(os.path.join(rem_render_dir, f"{fid}.png"), d_full.shape)
        if target_prior_available:
            tgt_seed = _load_target_object_seed(
                os.path.join(full_obj_dir, f"{fid}.png"),
                d_full.shape,
                target_id_list,
            )
        else:
            tgt_seed = np.zeros(d_full.shape, dtype=np.uint8)

        seed, target_seed, target_hole = _compute_local_seed(
            d_full,
            d_rem,
            gray,
            tgt_seed,
            target_keep_topk,
            dark_threshold,
        )

        raw_target_area = int(np.sum(tgt_seed > 0))
        filtered_target_area = int(np.sum(target_seed > 0))
        if raw_target_area > 0 and filtered_target_area < int(raw_target_area * 0.80):
            prior_trim_warnings.append(
                f"{fid}: target prior trimmed ({raw_target_area}->{filtered_target_area})"
            )

        local_seed[fid] = seed
        target_object_seed[fid] = target_seed
        target_hole_seed[fid] = target_hole
        depth_full_all[fid] = d_full
        depth_removed_all[fid] = d_rem

    coarse_masks: Dict[str, np.ndarray] = {}
    coarse_warnings: List[str] = []

    for tgt in frame_ids:
        h, w = local_seed[tgt].shape
        vote_sum = np.zeros((h, w), dtype=np.float32)

        local_float = local_seed[tgt].astype(np.float32)
        target_float = target_hole_seed[tgt].astype(np.float32)
        for src in frame_ids:
            if src == tgt:
                continue
            votes = _project_mask_votes(
                source_mask01=local_seed[src],
                source_depth=depth_full_all[src],
                src_cam=cameras[src],
                tgt_cam=cameras[tgt],
                sample_stride=sample_stride,
            )
            if votes.shape != vote_sum.shape:
                votes = cv2.resize(votes, (w, h), interpolation=cv2.INTER_NEAREST)
            vote_sum += votes

        n_ref = max(1, len(frame_ids) - 1)
        vote_norm = vote_sum / float(n_ref)

        local_ratio = float(np.mean(local_seed[tgt] > 0))
        seed_flood = local_ratio > 0.55

        if seed_flood:
            score = 0.20 * local_float + 0.70 * vote_norm + 0.10 * target_float
            coarse = (score >= max(float(aggregate_threshold), 0.40)).astype(np.uint8)
            coarse_warnings.append(
                f"{tgt}: local seed flood ({local_ratio:.4f}), switched to vote-dominant coarse"
            )
        else:
            score = 0.62 * local_float + 0.28 * vote_norm + 0.10 * target_float
            coarse = (score >= float(aggregate_threshold)).astype(np.uint8)

        if morph_close > 0:
            coarse = cv2.morphologyEx(coarse, cv2.MORPH_CLOSE, _kernel(morph_close))
        if morph_open > 0:
            coarse = cv2.morphologyEx(coarse, cv2.MORPH_OPEN, _kernel(morph_open))

        coarse = _fill_holes(coarse)
        coarse = _remove_small_components(coarse, min_component_area)

        target_anchor_source = target_hole_seed[tgt].astype(np.uint8)
        target_anchor = cv2.dilate(target_anchor_source, _kernel(2), iterations=1)
        if int(np.sum(target_anchor)) > 0:
            coarse = _keep_components_touching(coarse, target_anchor)

        coarse = _fill_holes(coarse)

        # Rescue oversized masks (common in boundary-touching/flooded frames).
        coarse_area = int(np.sum(coarse > 0))
        frame_area = int(h * w)
        if coarse_area > int(frame_area * 0.85):
            rescue = (vote_norm >= max(float(aggregate_threshold), 0.42)).astype(np.uint8)
            if morph_open > 0:
                rescue = cv2.morphologyEx(rescue, cv2.MORPH_OPEN, _kernel(morph_open))
            rescue = _remove_small_components(rescue, max(64, int(min_component_area)))
            if int(np.sum(target_anchor)) > 0:
                rescue = _keep_components_touching(rescue, target_anchor)

            rescue_area = int(np.sum(rescue > 0))
            if rescue_area > 0 and rescue_area < int(coarse_area * 0.70):
                coarse = rescue.astype(np.uint8)
                coarse_warnings.append(
                    f"{tgt}: oversized coarse rescue ({coarse_area}->{rescue_area})"
                )

        if int(coarse.sum()) == 0:
            coarse = cv2.dilate(local_seed[tgt], _kernel(3), iterations=1)
            coarse = _remove_small_components(coarse, 1)

        coarse_masks[tgt] = coarse
        coarse_png = (coarse * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(coarse_dir, f"{tgt}.png"), coarse_png)
        np.save(os.path.join(scores_dir, f"coarse_score_{tgt}.npy"), score.astype(np.float32))

        if save_debug:
            image_bgr = cv2.imread(os.path.join(rem_render_dir, f"{tgt}.png"), cv2.IMREAD_COLOR)
            if image_bgr is None:
                image_bgr = np.zeros((h, w, 3), dtype=np.uint8)
            depth_diff_vis = _depth_difference_vis(depth_full_all[tgt], depth_removed_all[tgt])
            cv2.imwrite(os.path.join(overlays_dir, f"depth_difference_{tgt}.png"), depth_diff_vis)

            hole_seed_png = (target_hole_seed[tgt] * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(overlays_dir, f"hole_seed_{tgt}.png"), hole_seed_png)

            vote_vis = _heatmap_vis(vote_norm)
            cv2.imwrite(os.path.join(overlays_dir, f"cross_view_voting_{tgt}.png"), vote_vis)

            coarse_overlay = overlay_mask(image_bgr, coarse, color=(0, 140, 255), alpha=0.45)
            cv2.imwrite(os.path.join(overlays_dir, f"coarse_overlay_{tgt}.png"), coarse_overlay)

            if int(np.sum(target_object_seed[tgt])) > 0:
                target_overlay = overlay_mask(image_bgr, target_object_seed[tgt], color=(255, 120, 0), alpha=0.40)
                cv2.imwrite(os.path.join(overlays_dir, f"target_prior_{tgt}.png"), target_overlay)

            if int(np.sum(target_hole_seed[tgt])) > 0:
                hole_overlay = overlay_mask(image_bgr, target_hole_seed[tgt], color=(0, 220, 220), alpha=0.40)
                cv2.imwrite(os.path.join(overlays_dir, f"hole_seed_overlay_{tgt}.png"), hole_overlay)
                cv2.imwrite(os.path.join(overlays_dir, f"target_hole_prior_{tgt}.png"), hole_overlay)

            ys, xs = np.where(coarse > 0)
            bbox_img = image_bgr.copy()
            if ys.size > 0 and xs.size > 0:
                y0, y1 = int(ys.min()), int(ys.max())
                x0, x1 = int(xs.min()), int(xs.max())
                cv2.rectangle(bbox_img, (x0, y0), (x1, y1), (0, 255, 255), 2)
            cv2.imwrite(os.path.join(overlays_dir, f"coarse_bbox_{tgt}.png"), bbox_img)

    coarse_warnings.extend(prior_trim_warnings)

    with open(os.path.join(logs_dir, "coarse_warnings.txt"), "w", encoding="utf-8") as f:
        for w in coarse_warnings:
            f.write(w + "\n")

    return {
        "frame_ids": frame_ids,
        "cameras": cameras,
        "coarse_masks": coarse_masks,
        "local_seed_masks": local_seed,
        "target_hole_masks": target_hole_seed,
        "depth_removed": depth_removed_all,
        "removed_render_dir": rem_render_dir,
    }


