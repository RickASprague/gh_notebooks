"""SegFormer-B5 teacher logits for Cityscapes at HALF resolution -> /data/tmp/cityscape/segformer/.

Same preprocessing as /data/embed/utils/embed/cityscape.py (which made the DINOv3 / I-JEPA / gtFine
cache in /data/embed/cityscape), so row i of every output is /data/embed/cityscape/<split>/paths.npy[i]:

  - leftImg8bit 2048x1024 -> 1024x512, PIL Image.resize(BILINEAR) on uint8 RGB (antialiased), no crop
  - rescale 1/255, ImageNet mean/std (SegFormer processor defaults), float32 input
  - whole 1024x512 frame in one pass (no sliding window), torch.autocast(fp16), fp32 weights
  - capture the decode-head logits: 1/4 input res, pre-softmax, not upsampled

Writes
  /data/tmp/cityscape/segformer/<split>.logits.npy  [N,19,128,256] f16
  /data/tmp/cityscape/segformer/<split>.card.json   provenance

    cd <this project dir>         # needs `uv sync` first
    uv run python/cache.py                       # train val test
    uv run python/cache.py --split val --limit 8 --out /tmp/seg_test   # smoke test, never --limit into the real dir
"""
import argparse
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import transformers
from PIL import Image
from transformers import SegformerForSemanticSegmentation

MODEL = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
SRC = Path("/data/datasets/cityscape")
INDEX = Path("/data/embed/cityscape")          # paths.npy row order shared with the embed cache
OUT = Path("/data/tmp/cityscape/segformer")
SIZE = (1024, 512)                              # (W, H)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

ap = argparse.ArgumentParser()
ap.add_argument("--split", nargs="+", default=["train", "val", "test"])
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--out", type=Path, default=OUT, help="output dir (tests: anywhere but the real cache)")
a = ap.parse_args()
OUT = a.out


def image_paths(split):
    idx = INDEX / split / "paths.npy"
    if idx.exists():                            # keep the embed cache's row order exactly
        paths = [Path(p.decode()) for p in np.load(idx)]
    else:
        paths = sorted((SRC / "leftImg8bit" / split).glob("*/*_leftImg8bit.png"))
    return paths[: a.limit]


class HalfRes(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.mean = torch.tensor(MEAN).view(3, 1, 1)
        self.std = torch.tensor(STD).view(3, 1, 1)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        assert im.size == (2048, 1024), (self.paths[i], im.size)
        im = im.resize(SIZE, Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
        return i, (x - self.mean) / self.std


OUT.mkdir(parents=True, exist_ok=True)
model = SegformerForSemanticSegmentation.from_pretrained(MODEL).cuda().eval()
K = model.config.num_labels

for split in a.split:
    paths = image_paths(split)
    N = len(paths)
    f = OUT / f"{split}.logits.npy"
    logits = np.lib.format.open_memmap(f, mode="w+", dtype=np.float16, shape=(N, K, SIZE[1] // 4, SIZE[0] // 4))
    dl = torch.utils.data.DataLoader(HalfRes(paths), batch_size=a.batch, num_workers=8, pin_memory=True)
    t0 = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for i, x in dl:
            z = model(pixel_values=x.cuda(non_blocking=True)).logits
            logits[i.numpy()] = z.half().cpu().numpy()
    logits.flush()
    del logits
    wall = time.time() - t0
    card = {"model_id": MODEL, "script": str(Path(__file__).resolve()), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0),
            "dataset": {"root": str(SRC), "split": split, "frames": N,
                        "row_alignment": f"row i = {INDEX / split / 'paths.npy'}[i]"},
            "preprocessing": {"resize": "2048x1024 -> 1024x512 PIL BILINEAR (antialiased), no crop",
                              "rescale": "1/255", "mean": MEAN, "std": STD,
                              "compute": "torch.autocast(fp16), fp32 weights, whole frame, no sliding window"},
            "captured": {"tensor": "logits (decode head, 1/4 input res, pre-softmax, not upsampled)",
                         "classes": [model.config.id2label[k] for k in range(K)]},
            "files": [{"path": str(f), "shape": [N, K, SIZE[1] // 4, SIZE[0] // 4], "dtype": "float16",
                       "axes": ["frame", "class", "row", "col"]}],
            "wall_time_s": round(wall, 1), "batch_size": a.batch}
    (OUT / f"{split}.card.json").write_text(json.dumps(card, indent=2) + "\n")
    print(f"{split}: {N} frames -> {f} in {wall:.0f}s")
