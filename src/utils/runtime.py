"""Process configuration, deterministic seeds, and durable artifact writes."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
import yaml

from data.download_data import ROOT

RESULTS = ROOT / "results"
METRICS = RESULTS / "metrics"
CHECKPOINTS = RESULTS / "checkpoints"
SEEDS = (42, 102, 202)
EXPERIMENTS = ("mobile", "resnet", "background", "consistency", "proposed")


def load_config(experiment: str) -> dict:
    configs = ROOT / "configs"
    common = yaml.safe_load((configs / "common.yaml").read_text(encoding="utf-8"))
    variant = yaml.safe_load((configs / f"{experiment}.yaml").read_text(encoding="utf-8"))
    return common | variant


def seed_everything(seed: int, threads: int) -> None:
    if os.environ.get("PYTHONHASHSEED") != str(seed):
        raise RuntimeError(f"Set PYTHONHASHSEED={seed} before starting this process")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def device_for(setting: str) -> torch.device:
    if setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(setting)


def dump_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    temp.replace(path)


def save_torch(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def metadata(device: torch.device) -> dict:
    versions = {}
    for package in ("torch", "torchvision", "numpy", "scipy", "scikit-learn", "Pillow", "PyYAML"):
        versions[package] = importlib.metadata.version(package)
    return {
        "python": platform.python_version(), "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(), "logical_cores": os.cpu_count(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "packages": versions,
    }
