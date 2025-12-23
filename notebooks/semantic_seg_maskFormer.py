# =========================================================
# 0. Python Path：保证能 import dinov2
# =========================================================
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]  # dinov2/
sys.path.insert(0, str(REPO_ROOT))

# =========================================================
# 1. 标准库 & 第三方 imports
# =========================================================
import os
import argparse
import urllib
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import mmcv
from mmcv.runner import load_checkpoint
from mmseg.apis import init_segmentor, inference_segmentor

# =========================================================
# 2. 关键：注册 Mask2Former 到 mmseg registry
#    （不 import 会直接 init_segmentor 失败）
# =========================================================
import dinov2.eval.segmentation_m2f.models.segmentors
import dinov2.eval.segmentation.utils.colormaps as colormaps


# =========================================================
# 3. 工具函数
# =========================================================
def load_config_from_url(url: str) -> mmcv.Config:
    """从 URL 加载 mmcv config"""
    with urllib.request.urlopen(url) as f:
        cfg_str = f.read().decode()
    return mmcv.Config.fromstring(cfg_str, file_format=".py")


def load_image(path_or_url: str) -> Image.Image:
    """
    加载图像：
    - 支持 http / https
    - 支持本地路径
    """
    if path_or_url.startswith(("http://", "https://")):
        with urllib.request.urlopen(path_or_url) as f:
            return Image.open(f).convert("RGB")
    else:
        path = Path(path_or_url)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        return Image.open(path).convert("RGB")


# =========================================================
# 4. 可视化：ADE20K colormap
# =========================================================
DATASET_COLORMAPS = {
    "ade20k": colormaps.ADE20K_COLORMAP,
}


def render_segmentation(segmentation_logits: np.ndarray,
                        dataset: str = "ade20k") -> Image.Image:
    """
    将 segmentation logits 转为彩色 mask
    """
    colormap = DATASET_COLORMAPS[dataset]
    colormap_array = np.array(colormap, dtype=np.uint8)
    segmentation_values = colormap_array[segmentation_logits + 1]
    return Image.fromarray(segmentation_values)


# =========================================================
# 5. 构建 Mask2Former (DINOv2 backbone)
# =========================================================
def build_model(config_path: str,
                checkpoint_path: str,
                device: str = "cuda"):

    print("[INFO] Loading config...")
    cfg = mmcv.Config.fromfile(config_path)

    print("[INFO] Building model...")
    model = init_segmentor(cfg)

    print("[INFO] Loading checkpoint from local path...")
    load_checkpoint(model, checkpoint_path, map_location="cpu")

    model.to(device)
    model.eval()

    print("[INFO] Mask2Former (DINOv2) model ready!")
    return model



# =========================================================
# 6. 推理函数
# =========================================================
@torch.no_grad()
def run_inference(model,
                  image: Image.Image) -> np.ndarray:
    """
    单张图像 semantic segmentation
    """
    # mmseg 使用 BGR
    array = np.array(image)[:, :, ::-1]

    segmentation_logits = inference_segmentor(model, array)[0]
    return segmentation_logits


# =========================================================
# 7. 参数解析
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="DINOv2 + Mask2Former semantic segmentation"
    )

    parser.add_argument(
        "--checkpoint-path",
        default='/mnt/nas/fruit_dataset/wyn/202507/describe_anything_checkpoint/checkpoints/.cache/hub/checkpoints/dinov2_vitg14_ade20k_m2f.pth',
        type=str,
        required=False,
        help="Path to the checkpoint file"
    )

    parser.add_argument(
        "--config-path",
        default='/home/nya/code/code/2-Reasoning-Seg/dinov2/dinov2/configs/dinov2_vitg14_ade20k_m2f_config.py',
        type=str,
        required=False,
        help="Path to the config file"
    )

    parser.add_argument(
        "--image",
        default='/home/nya/code/DataSets/LLM-Seg40K/LVIS/img/0A37FD7806FBFDCD98032AC25118727E_01_69.jpg',
        type=str,
        required=False,
        help="Image path or URL"
    )

    parser.add_argument(
        "--out-dir",
        type=str,
        default="./seg_out",
        help="Output directory"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"]
    )

    return parser.parse_args()


# =========================================================
# 8. main
# =========================================================
def main():
    args = parse_args()

    DINOV2_BASE_URL = "https://dl.fbaipublicfiles.com/dinov2"

    # 1️⃣ 模型
    model = build_model(
        config_path=args.config_path,
        checkpoint_path=args.checkpoint_path,
        device=args.device,
    )

    # 2️⃣ 图像
    image = load_image(args.image)

    # 3️⃣ 推理
    segmentation_logits = run_inference(model, image)

    # 4️⃣ 渲染
    segmented_image = render_segmentation(
        segmentation_logits,
        dataset="ade20k"
    )

    # 5️⃣ 保存
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(
        args.out_dir,
        Path(args.image).stem + "_m2f_ade20k.png"
    )
    segmented_image.save(out_path)

    print(f"[INFO] Saved result to: {out_path}")


# =========================================================
# 9. Entry
# =========================================================
if __name__ == "__main__":
    main()
