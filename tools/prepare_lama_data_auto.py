import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter
from distutils.dir_util import copy_tree
from tqdm import tqdm


def enlarge(input_dir: str, output_dir: str, expand_pixels: int = 10, min_area: int = 50) -> None:
    """Expand mask boundaries and remove tiny components."""
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Mask input directory not found: {input_dir}")

    os.makedirs(output_dir, exist_ok=True)
    file_list = sorted([f for f in os.listdir(input_dir) if f.endswith(".png")])
    if not file_list:
        raise RuntimeError(f"No PNG masks found in: {input_dir}")

    for filename in tqdm(file_list, desc="enlarge masks", unit="file"):
        file_path = os.path.join(input_dir, filename)
        mask = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue

        mask = (mask >= 128).astype(np.uint8) * 255
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        cleaned = np.zeros_like(mask)

        found_any = False
        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area >= int(min_area):
                cleaned[labels == i] = 255
                found_any = True

        if (not found_any) and num_labels > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            cleaned[labels == largest] = 255

        pil_mask = Image.fromarray(cleaned).convert("L")
        if expand_pixels > 0:
            expanded = pil_mask.filter(ImageFilter.MaxFilter(size=2 * int(expand_pixels) + 1))
        else:
            expanded = pil_mask

        binary_mask = expanded.point(lambda p: 255 if p > 127 else 0)
        binary_mask.save(os.path.join(output_dir, filename))


def _read_iterations() -> int:
    cfg_path = os.path.join("config", "object_distill", "train_distill.json")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Missing config file: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    iters = int(cfg.get("iterations", -1))
    if iters <= 0:
        raise RuntimeError("Invalid iterations in config/object_distill/train_distill.json")
    return iters


def _resolve_mask_input(args) -> str:
    if args.mask_dir:
        return args.mask_dir

    return os.path.join(args.model_path, "auto_mask", "final_masks")


def copy_inpaint2lama_virtual(args) -> None:
    source_path = args.source_path
    model_path = args.model_path
    scene_name = Path(source_path).name

    input_mask_dir = _resolve_mask_input(args)
    if not os.path.isdir(input_mask_dir):
        raise FileNotFoundError(
            "Mask directory not found. "
            f"Checked: {input_mask_dir}. "
            "Pass --mask_dir or run auto mask pipeline first."
        )

    target_mask_dir = os.path.join(source_path, "inpaint_2d_unseen_mask_virtual")
    os.makedirs(target_mask_dir, exist_ok=True)
    enlarge(
        input_dir=input_mask_dir,
        output_dir=target_mask_dir,
        expand_pixels=args.expand_pixels,
        min_area=args.min_area,
    )

    unseen_mask_path = target_mask_dir
    vanilla_virtual_image = os.path.join(model_path, f"virtual/ours_{args.iterations}")
    removed_virtual_image = os.path.join(model_path, f"virtual/ours_object_removal/iteration_{args.iterations}")

    removed_renders = os.path.join(removed_virtual_image, "renders")
    vanilla_depth = os.path.join(vanilla_virtual_image, "depth")
    removed_depth = os.path.join(removed_virtual_image, "depth")

    for p in [removed_renders, vanilla_depth, removed_depth]:
        if not os.path.isdir(p):
            raise FileNotFoundError(f"Required virtual output not found: {p}")

    lama_color_path = f"./LaMa/data/color/360_{scene_name}_virtual"
    lama_depth_path = f"./LaMa/data/depth/360_{scene_name}_virtual"
    os.makedirs(lama_color_path, exist_ok=True)
    os.makedirs(lama_depth_path, exist_ok=True)
    os.makedirs(os.path.join(lama_depth_path, "depth_original"), exist_ok=True)

    copy_tree(removed_renders, lama_color_path)
    copy_tree(vanilla_depth, os.path.join(lama_depth_path, "depth_original"))
    copy_tree(removed_depth, lama_depth_path)

    for filename in sorted(os.listdir(unseen_mask_path)):
        if filename.endswith(".png"):
            new_name = filename.replace(".png", "_mask.png")
            src_file = os.path.join(unseen_mask_path, filename)
            dst_file = os.path.join(lama_depth_path, new_name)
            shutil.copy2(src_file, dst_file)

    for filename in sorted(os.listdir(lama_depth_path)):
        if filename.endswith("_mask.png"):
            src_file = os.path.join(lama_depth_path, filename)
            dst_file = os.path.join(lama_color_path, filename)
            shutil.copy2(src_file, dst_file)



def copy_lama2inpaint_virtual(args) -> None:
    source_path = args.source_path
    model_path = args.model_path
    scene_name = Path(source_path).name

    image_inpaint_unseen_path = os.path.join(source_path, "images_inpaint_unseen_virtual")
    os.makedirs(image_inpaint_unseen_path, exist_ok=True)

    inpainted_color_path = f"./LaMa/output/color/360_{scene_name}_virtual"
    inpainted_depth_path = f"./LaMa/output/depth/360_{scene_name}_virtual"

    if not os.path.isdir(inpainted_color_path):
        raise FileNotFoundError(f"Missing LaMa output color dir: {inpainted_color_path}")
    if not os.path.isdir(inpainted_depth_path):
        raise FileNotFoundError(f"Missing LaMa output depth dir: {inpainted_depth_path}")

    copy_tree(inpainted_color_path, image_inpaint_unseen_path)

    for filename in os.listdir(image_inpaint_unseen_path):
        old_file = os.path.join(image_inpaint_unseen_path, filename)
        if filename.endswith("_mask.png"):
            os.rename(old_file, os.path.join(image_inpaint_unseen_path, filename.replace("_mask.png", ".JPG")))
        elif filename.endswith(".png"):
            os.rename(old_file, os.path.join(image_inpaint_unseen_path, filename.replace(".png", ".JPG")))

    images_path = f"images_{args.resolution}" if args.resolution != 1 else "images"
    source_images_dir = os.path.join(source_path, images_path)
    if not os.path.isdir(source_images_dir):
        raise FileNotFoundError(f"Missing source image dir: {source_images_dir}")

    for filename in os.listdir(source_images_dir):
        if "test_" in filename:
            shutil.copy2(os.path.join(source_images_dir, filename), os.path.join(image_inpaint_unseen_path, filename))

    inpainted_depth_list = sorted(
        [f for f in os.listdir(inpainted_depth_path) if f.endswith(".npy")],
        key=lambda x: int("".join(filter(str.isdigit, x)) or 0),
    )

    removed_virtual_depth_completed = os.path.join(
        model_path,
        f"virtual/ours_object_removal/iteration_{args.iterations}/depth_completed",
    )
    os.makedirs(removed_virtual_depth_completed, exist_ok=True)

    for filename in inpainted_depth_list:
        shutil.copy2(
            os.path.join(inpainted_depth_path, filename),
            os.path.join(removed_virtual_depth_completed, filename),
        )



def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-mask aware LaMa data preparation")
    parser.add_argument("-s", "--source_path", type=str, required=True, help="e.g. data/inpaint360/doppelherz")
    parser.add_argument("-m", "--model_path", type=str, required=True, help="e.g. output/inpaint360/doppelherz")
    parser.add_argument("-r", "--resolution", type=int, required=True)

    parser.add_argument("--inpaint2lama", action="store_true", help="copy data into LaMa folder")
    parser.add_argument("--mask_dir", type=str, default=None, help="auto mask directory, default: output/<dataset>/<scene>/auto_mask/final_masks")
    parser.add_argument("--expand_pixels", type=int, default=10, help="mask dilation pixels before LaMa")
    parser.add_argument("--min_area", type=int, default=50, help="min component area for mask cleaning")
    args = parser.parse_args()

    args.iterations = _read_iterations()

    if args.inpaint2lama:
        copy_inpaint2lama_virtual(args)
    else:
        copy_lama2inpaint_virtual(args)


if __name__ == "__main__":
    main()
