import sys
from pathlib import Path

# === 关键 1：把 dinov2 仓库根目录加入 PYTHONPATH ===
REPO_ROOT = Path(__file__).resolve().parents[1]  # dinov2/
sys.path.insert(0, str(REPO_ROOT))

# === 关键 2：显式注册 DinoV2 到 mmseg registry ===
import dinov2.eval.segmentation.models

from pathlib import Path
import math
import itertools
from functools import partial
import urllib





import torch
import torch.nn.functional as F
from mmseg.apis import init_segmentor, inference_segmentor
import mmcv
from mmcv.runner import load_checkpoint
from PIL import Image
import numpy as np
import dinov2.eval.segmentation.utils.colormaps as colormaps

# -----------------------------
# 1. 添加仓库路径
# -----------------------------
 # 根据你的目录修改

# -----------------------------
# 2. CenterPadding 类
# -----------------------------
class CenterPadding(torch.nn.Module):
    def __init__(self, multiple):
        super().__init__()
        self.multiple = multiple

    def _get_pad(self, size):
        new_size = math.ceil(size / self.multiple) * self.multiple
        pad_size = new_size - size
        pad_size_left = pad_size // 2
        pad_size_right = pad_size - pad_size_left
        return pad_size_left, pad_size_right

    @torch.inference_mode()
    def forward(self, x):
        pads = list(itertools.chain.from_iterable(self._get_pad(m) for m in x.shape[:1:-1]))
        return F.pad(x, pads)

# -----------------------------
# 3. 创建 segmenter
# -----------------------------
def create_segmenter(cfg, backbone_model):
    model = init_segmentor(cfg)
    model.backbone.forward = partial(
        backbone_model.get_intermediate_layers,
        n=cfg.model.backbone.out_indices,
        reshape=True,
    )
    if hasattr(backbone_model, "patch_size"):
        model.backbone.register_forward_pre_hook(lambda _, x: CenterPadding(backbone_model.patch_size)(x[0]))
    model.init_weights()
    return model

# -----------------------------
# 4. 禁用 memory-efficient attention
# -----------------------------
def disable_memory_efficient(module):
    for m in module.modules():
        if hasattr(m, "attn") and hasattr(m.attn, "memory_efficient"):
            m.attn.memory_efficient = False

# -----------------------------
# 5. 配置 backbone
# -----------------------------
BACKBONE_SIZE = "large"  # small/base/large/giant
backbone_archs = {
    "small": "vits14",
    "base": "vitb14",
    "large": "vitl14",
    "giant": "vitg14",
}
backbone_arch = backbone_archs[BACKBONE_SIZE]
backbone_name = f"dinov2_{backbone_arch}"

repo_dir = "/home/nya/code/code/2-Reasoning-Seg/dinov2"  # 本地仓库路径
backbone_model = torch.hub.load(repo_or_dir=repo_dir, model=backbone_name, source='local')
backbone_model.eval().cuda()
disable_memory_efficient(backbone_model)

print("Backbone loaded and memory-efficient attention disabled!")

# -----------------------------
# 6. 配置 segmentation head
# -----------------------------
HEAD_SCALE_COUNT = 3
HEAD_DATASET = "voc2012"  # ade20k / voc2012
HEAD_TYPE = "ms"  # ms / linear
DINOV2_BASE_URL = "https://dl.fbaipublicfiles.com/dinov2"
head_config_url = f"{DINOV2_BASE_URL}/{backbone_name}/{backbone_name}_{HEAD_DATASET}_{HEAD_TYPE}_config.py"
head_checkpoint_url = f"{DINOV2_BASE_URL}/{backbone_name}/{backbone_name}_{HEAD_DATASET}_{HEAD_TYPE}_head.pth"

def load_config_from_url(url: str) -> str:
    with urllib.request.urlopen(url) as f:
        return f.read().decode()

cfg_str = load_config_from_url(head_config_url)
cfg = mmcv.Config.fromstring(cfg_str, file_format=".py")
if HEAD_TYPE == "ms":
    cfg.data.test.pipeline[1]["img_ratios"] = cfg.data.test.pipeline[1]["img_ratios"][:HEAD_SCALE_COUNT]
    print("scales:", cfg.data.test.pipeline[1]["img_ratios"])

model = create_segmenter(cfg, backbone_model)
load_checkpoint(model, head_checkpoint_url, map_location="cpu")
model.cuda().eval()

print("Segmentation head loaded!")

# -----------------------------
# 7. 加载示例图片
# -----------------------------
EXAMPLE_IMAGE_URL = "https://dl.fbaipublicfiles.com/dinov2/images/example.jpg"

def load_image_from_url(url: str) -> Image.Image:
    with urllib.request.urlopen(url) as f:
        return Image.open(f).convert("RGB")

image = load_image_from_url(EXAMPLE_IMAGE_URL)

# -----------------------------
# 8. 渲染函数
# -----------------------------
DATASET_COLORMAPS = {
    "ade20k": colormaps.ADE20K_COLORMAP,
    "voc2012": colormaps.VOC2012_COLORMAP,
}

def render_segmentation(segmentation_logits, dataset):
    colormap = DATASET_COLORMAPS[dataset]
    colormap_array = np.array(colormap, dtype=np.uint8)
    segmentation_values = colormap_array[segmentation_logits + 1]
    return Image.fromarray(segmentation_values)

# -----------------------------
# 9. 推理并可视化
# -----------------------------
array = np.array(image)[:, :, ::-1]  # RGB -> BGR
segmentation_logits = inference_segmentor(model, array)[0]
segmented_image = render_segmentation(segmentation_logits, HEAD_DATASET)
segmented_image.save(f'/home/nya/code/code/2-Reasoning-Seg/dinov2/notebooks/seg_out/segmented_image_{BACKBONE_SIZE}.png')
