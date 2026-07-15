# ProSuMask-360

<p align="center">
  <b>Automatic virtual-view inpainting mask preparation for object-aware 360-degree Gaussian scene inpainting</b>
</p>

<p align="center">
  <a href="#installation">Installation</a> |
  <a href="#datasets">Datasets</a> |
  <a href="#running-the-pipeline">Run</a> |
  <a href="#mask-evaluation">Evaluation</a> |
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="docs/assets/teaser.png" width="96%" alt="ProSuMask-360 teaser">
</p>

ProSuMask-360 is an automatic virtual-view mask generation pipeline for 360-degree Gaussian-splatting object removal. Built on Inpaint360GS, it replaces interactive virtual-view mask refinement with a geometry-aware coarse-to-refined workflow and connects directly to LaMa color/depth completion and 3DGS inpainting.

Datasets, model checkpoints, generated masks, and experiment outputs are not included in this repository.

## Highlights

- Automatic virtual-view mask preparation for object removal in 360-degree Gaussian scenes.
- Stage-A coarse proposal from object priors, depth differences, missing-depth cues, and cross-view voting.
- Stage-B support refinement that removes over-extended background regions while preserving valid target holes.
- Direct compatibility with the Inpaint360GS color/depth inpainting and 3DGS optimization workflow.
- Mask-quality evaluation script for IoU, Dice/F1, precision, recall, Boundary-F1, area ratio, over-mask, and under-mask metrics.

## Pipeline

<p align="center">
  <img src="docs/assets/pipeline.png" width="96%" alt="ProSuMask-360 pipeline">
</p>

The public workflow has three entry points:

```bash
bash run_seg.sh
bash run_remove_auto.sh
bash run_inpaint_auto.sh
```

## Method Overview

### Stage A: Coarse Proposal

Stage A builds a conservative candidate mask from target-object priors, full-versus-removed depth differences, missing-depth and dark-hole cues, and geometric cross-view voting.

<p align="center">
  <img src="docs/assets/stage_a_examples.png" width="96%" alt="Stage-A coarse mask generation examples">
</p>

For ordinary frames, the implemented coarse score is:

```text
score = 0.62 * local_seed + 0.28 * cross_view_vote + 0.10 * target_hole_seed
```

The score is thresholded by `aggregate_threshold`, followed by morphology, hole filling, small-component removal, and target-anchor filtering. A vote-dominant fallback handles locally flooded seeds.

### Stage B: Support Refinement

Stage B reprojects valid background evidence from other virtual views into the current view. Pixels with sufficient cross-view background support are removed, while missing-depth and target-hole cores are protected.

<p align="center">
  <img src="docs/assets/stage_b_examples.png" width="96%" alt="Stage-B support refinement examples">
</p>

The cleanup includes high-support non-core removal, core-connected component selection, small and seam-like component removal, support-group pruning and recovery, target/local anchor checks, and final connected-component limiting.

### Temporary Occluders

With no surrounding IDs, the target is removed and masks are generated in one pass. When temporary surrounding IDs are provided, the script first generates target-only masks, then rebuilds removal outputs with the target and occluders using the same virtual-camera radius. Temporary objects are restored during final optimization, preventing their holes from entering the target mask.

### Mask Comparison

<p align="center">
  <img src="docs/assets/mask_comparison.png" width="96%" alt="Mask comparison with baselines">
</p>

### Stage-B Ablation

<p align="center">
  <img src="docs/assets/stage_b_ablation.png" width="82%" alt="Stage-B ablation heatmap">
</p>

## Repository Layout

```text
ProSuMask-360/
  arguments/                 command-line model arguments
  config/                    training, removal, and inpainting configs
  gaussian_renderer/         Gaussian rendering code
  gaussian_splatting/        vanilla 3DGS training dependency
  LaMa/                      2D color/depth inpainting dependency
  scene/                     scene and dataset loaders
  seg/                       segmentation and mask association
  tools/
    aura_coarse_mask.py      Stage-A proposal generation
    gic_refine_mask.py       Stage-B refinement
    auto_mask_pipeline.py    complete automatic mask pipeline
    eval_mask_quality.py     mask-level evaluation
  run_seg.sh                 object-aware 3DGS preparation
  run_remove_auto.sh         removal, virtual views, and mask generation
  run_inpaint_auto.sh        LaMa and 3DGS inpainting
```

## Installation

The pipeline uses separate Conda environments for the main 3DGS pipeline and LaMa. Follow [docs/install.md](docs/install.md) for the tested CUDA/PyTorch setup and checkpoint locations.

```bash
conda activate inpaint360gs
bash install.sh
```

## Datasets

This repository does not redistribute datasets. Please download the data from the original project pages and follow their licenses/terms.

We use the following public data sources:

| Source | Scenes used | Download |
|---|---|---|
| Inpaint360GS `inpaint360` split | the 11 official scenes released by Inpaint360GS, including 4 multi-object scenes and 7 single-object scenes | [Project page](https://dfki-av.github.io/inpaint360gs/) / [Google Drive](https://drive.google.com/drive/folders/1UIOPtSJ638VxqLm4yMEcE9hE5mGBwuHH?usp=sharing) |
| Inpaint360GS `others` split | `bear`, `kitchen` | [Project page](https://dfki-av.github.io/inpaint360gs/) / same dataset download script |
| 360-USID | `carton`, `newcone` | [AuraFusion360 project page](https://kkennethwu.github.io/aurafusion360/) / Google Drive / Hugging Face |

The Inpaint360GS data can be downloaded with:

```bash
bash scripts/download_inpaint360gs_dataset.sh
```

For 360-USID, download the dataset from the AuraFusion360 release page and place only the required scenes under `data/360-USID/`.

## Data Preparation

Prepare each scene as:

```text
data/<dataset>/<scene>/
  images/ or images_<resolution>/
  object_masks/ or object_masks_<resolution>/
  sparse/0/
```

Recommended layout:

```text
data/
  inpaint360/
    <11 official Inpaint360GS scenes>/
  others/
    bear/
    kitchen/
  360-USID/
    carton/
    newcone/
```

The original Inpaint360GS preparation helper remains available:

```bash
bash scripts/run_data_prepare.sh
```

For 360-USID, `images/` contains object-present training images. `test_images/`, `test_object_masks/`, and `unseen_masks/` are evaluation/reference data and must not be linked or copied into the training image directory. The dataset loader skips COLMAP cameras whose corresponding training image is absent.

If all object-present 360-USID images should be used for training, remove the LLFF-style `--eval` split from the relevant commands in `run_seg.sh`. The object-free `test_images/` remain external evaluation references.

## Running the Pipeline

### 1. Train object-aware Gaussians

Edit `dataset_name`, `scene`, and `resolution` in `run_seg.sh`, then run:

```bash
bash run_seg.sh
```

This stage trains vanilla 3DGS, generates segmentation masks, associates masks with 3D Gaussians, and performs semantic distillation.

### 2. Generate automatic masks

Edit the scene block at the top of `run_remove_auto.sh`:

```bash
dataset_name="inpaint360"
scene="car"
resolution=4
target_id="7"
target_surronding_id="None"
```

`target_id` contains objects that are permanently removed. `target_surronding_id` contains temporary occluders that are removed to improve visibility and restored during final 3DGS optimization. The spelling follows the original Inpaint360GS argument for compatibility.

Run:

```bash
bash run_remove_auto.sh
```

### 3. Inpaint the scene

```bash
DATASET_NAME=inpaint360 \
SCENE=car \
RESOLUTION=4 \
bash run_inpaint_auto.sh
```

The script reads masks from:

```text
output/<dataset>/<scene>/auto_mask/final_masks/
```

`MASK_DIR` can override this path. `EXPAND_PIXELS` and `MIN_AREA` control LaMa input preparation without modifying the saved ProSuMask masks.

## Parameters

The main mask-quality parameters are defined in `run_remove_auto.sh`:

```bash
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
```

Common adjustments:

| Observation | Adjustment |
|---|---|
| Coarse mask is too small | Lower `aggregate_threshold`. |
| Stage-B removes too much | Raise `visibility_threshold` and `non_core_support_threshold`. |
| Mask is too large | Raise `aggregate_threshold` or lower the support thresholds. |
| Small valid components disappear | Lower `min_component_area`; increase or disable `max_final_components`. |
| Thin leaked components remain | Increase `morph_open` or tighten leak/anchor parameters. |

Change one parameter group at a time and inspect the saved overlays before further tuning.

## Outputs

```text
output/<dataset>/<scene>/auto_mask/
  coarse_masks/
  refined_pre_component_masks/
  refined_masks/
  final_masks/
  overlays/
    final_nbs_coverage/
  scores/
  logs/
```

`final_masks/` is consumed by `run_inpaint_auto.sh`. `overlays/final_nbs_coverage/` places each final mask over the corresponding object-removed virtual render for coverage inspection.

## Mask Evaluation

`tools/eval_mask_quality.py` reports IoU, Dice/F1, precision, recall, Boundary-F1, area ratio, over-mask, and under-mask metrics against manually annotated virtual-view masks.

```bash
python tools/eval_mask_quality.py \
  --model_root output/<dataset> \
  --gt_root data/<ground-truth-root> \
  --scenes <scene1> <scene2> \
  --pred_subdir auto_mask/final_masks \
  --gt_subdir manual_gt_mask \
  --output_dir output/mask_quality/prosumask360 \
  --boundary_tolerance 2
```

## Acknowledgements

This codebase is built on [Inpaint360GS](https://github.com/dfki-av/Inpaint360GS) and retains its Apache-2.0 license and core 3D inpainting implementation. It also builds on Gaussian Splatting, Gaussian Grouping, CropFormer/HQ-SAM, and LaMa. Please follow the licenses and citation requirements of all upstream projects.

## License

See [LICENSE](LICENSE). Third-party directories retain their original licenses.

## Citation

The ProSuMask-360 citation will be added with the paper release. Until then, please also cite the upstream Inpaint360GS work when using this repository.
