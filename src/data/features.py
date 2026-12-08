"""Cache frozen features, keyed by the inputs that generated them."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader
import torchvision

from data.download_data import ROOT
from src.data.audit import SPLITS, read_rows
from src.data.images import CONDITIONS, Views
from src.models.classifier import WasteClassifier
from src.utils.runtime import save_torch, sha256


def feature_matrix(split: str, config: dict, model: WasteClassifier, device: torch.device) -> tuple[dict, float]:
    conditions = {
        "train": ("clean", "flip", *(f"train_{i}" for i in range(config["train_backgrounds"] if config["architecture"] == "mobilenet_v3_small" else 0))),
        "val": ("clean",),
        "test": CONDITIONS,
    }[split]
    key = {
        "split": sha256(SPLITS / f"{split}.csv"), "architecture": config["architecture"],
        "size": config["size"], "conditions": conditions, "device": str(device),
        "torch": torch.__version__, "vision": torchvision.__version__,
        "pillow": __import__("PIL").__version__, "numpy": __import__("numpy").__version__,
        "views": sha256(Path(__file__).with_name("images.py")),
        "model": sha256(ROOT / "src" / "models" / "classifier.py"),
    }
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:18]
    cache = ROOT / "data" / "cache" / f"{config['architecture']}-{split}-{digest}.pt"
    if cache.exists():
        cached = torch.load(cache, weights_only=True)
        return cached, cached["extraction_s"]

    start = perf_counter()
    dataset = Views(read_rows(split), config["size"], conditions)
    loader = DataLoader(dataset, batch_size=config["feature_batch_size"], shuffle=False)
    features, labels = [], []
    with torch.inference_mode():
        for batch_id, (images, targets) in enumerate(loader):
            per_image = []
            for view in images.unbind(dim=1):
                per_image.append(model.embed(view.to(device)).cpu())
            features.append(torch.stack(per_image, dim=1))
            labels.append(targets)
            if batch_id % 20 == 0:
                print(f"{config['architecture']} {split}: batch {batch_id + 1}/{len(loader)}", flush=True)
    value = {"features": torch.cat(features), "labels": torch.cat(labels), "conditions": conditions,
             "extraction_s": perf_counter() - start}
    save_torch(cache, value)
    return value, value["extraction_s"]
