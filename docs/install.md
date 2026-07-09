# Installation

ProSuMask-360 uses two isolated Conda environments: one for Gaussian Splatting and mask generation, and one for LaMa inpainting. The commands below match the original Inpaint360GS CUDA 11.8 setup.

## 1. Main environment

```bash
conda create -n inpaint360gs python=3.10 -y
conda activate inpaint360gs

pip install torch==2.0.0+cu118 \
  torchvision==0.15.1+cu118 \
  torchaudio==2.0.1+cu118 \
  --index-url https://download.pytorch.org/whl/cu118

bash install.sh
```

Download the CropFormer/HQ-SAM checkpoint `CropFormer_hornet_3x_03823a.pth` from the Adobe EntitySeg release and place it under:

```text
seg/weight/CropFormer_hornet_3x_03823a.pth
```

The exact filename expected by the segmentation code is configured in `seg/seg_config.json`.

## 2. LaMa environment

```bash
cd LaMa
conda env create -f conda_env.yml
conda activate lama
conda install pytorch torchvision torchaudio cudatoolkit=10.2 -c pytorch -y
pip install pytorch-lightning==1.2.9
cd ..
```

Download the `big-lama` checkpoint referenced by the upstream LaMa/Inpaint360GS setup and extract it under `LaMa/`.

## 3. Verification

```bash
conda activate inpaint360gs
python -c "import torch, cv2, open3d; print(torch.cuda.is_available())"
python -m py_compile tools/auto_mask_pipeline.py
bash -n run_remove_auto.sh
bash -n run_inpaint_auto.sh
```
