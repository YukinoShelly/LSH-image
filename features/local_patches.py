"""DINOv2 local descriptors for geometric verification of the E7 shortlist."""
from io import BytesIO

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from torchvision import transforms

from .extract import build_model, IMAGENET_MEAN, IMAGENET_STD


@torch.inference_mode()
def extract_patches(directories, image_ids, batch_size=24):
    """Keep the whole image, including the borders, on a 16 x 16 patch grid."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model = build_model("dinov2").encode
    transform = transforms.Compose([
        transforms.Resize((224, 224), antialias=True), transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    wanted = set(image_ids)
    patches = {}
    for directory in directories:
        for shard in sorted(directory.glob("part-*.parquet")):
            for batch in pq.ParquetFile(shard).iter_batches(columns=["id", "bytes"], batch_size=batch_size):
                ids, images = [], []
                for row in batch.to_pylist():
                    if row["id"] not in wanted:
                        continue
                    ids.append(row["id"])
                    with Image.open(BytesIO(row["bytes"])) as im:
                        images.append(transform(im.convert("RGB")))
                if images:
                    data = model.forward_features(torch.stack(images))["x_norm_patchtokens"]
                    data = torch.nn.functional.normalize(data, dim=2).cpu().numpy()
                    patches.update(zip(ids, data, strict=True))
    if patches.keys() != wanted:
        raise ValueError("missing image bytes for local verification")
    return patches
