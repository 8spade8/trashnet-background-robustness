"""Compute class-conditional Grad-CAM for the linear-probe models."""
import argparse
import json
from time import perf_counter_ns

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from data.download_data import CLASSES
from src.data.images import open_view, to_tensor
from src.evaluate import load_model
from src.models.classifier import WasteClassifier
from src.utils.runtime import METRICS, RESULTS, dump_json


def predict(model: WasteClassifier, image: Image.Image, temperature: float) -> tuple[np.ndarray, float]:
    device = next(model.parameters()).device
    data = to_tensor(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        start = perf_counter_ns()
        probabilities = (model(data) / temperature).softmax(dim=1).cpu().numpy()[0]
        elapsed = (perf_counter_ns() - start) / 1e6
    return probabilities, elapsed


def overlay(model: WasteClassifier, image: Image.Image, class_index: int) -> np.ndarray:
    device = next(model.parameters()).device
    with torch.no_grad():
        feature_map = model.backbone(to_tensor(image).unsqueeze(0).to(device))
    feature_map.requires_grad_(True)
    scores = model.head(feature_map.mean(dim=(2, 3)))[:, class_index]
    gradients = torch.autograd.grad(scores.sum(), feature_map)[0]
    cam = (gradients.mean(dim=(2, 3), keepdim=True) * feature_map).sum(dim=1, keepdim=True).relu()
    cam = F.interpolate(cam, (image.height, image.width), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam / cam.max().clamp_min(1e-12)).detach().cpu().numpy()
    rgb = np.asarray(image, dtype=np.float32) / 255
    mask = 0.62 * cam[..., None]
    colors = matplotlib.colormaps["magma"](cam)[..., :3]
    return np.clip((1 - mask) * rgb + mask * colors, 0, 1)


def case_confidence(row: dict) -> float:
    return row["probabilities"][CLASSES.index(row["predicted"])]


def explain(seed: int = 42) -> None:
    torch.set_num_threads(2)
    model, state = load_model("proposed", seed, torch.device("cpu"))
    metrics = json.loads((METRICS / f"proposed-{seed}.json").read_text(encoding="utf-8"))
    condition = "pattern"
    outcomes = metrics["conditions"][condition]["items"]
    success = max((row for row in outcomes if row["target"] == row["predicted"]), key=case_confidence)
    failure = max((row for row in outcomes if row["target"] != row["predicted"]), key=case_confidence)

    fig, axes = plt.subplots(2, 2, figsize=(3.4, 3.75), layout="constrained")
    records = []
    for label, row, pair in zip(("Correct", "Incorrect"), (success, failure), axes, strict=True):
        image = open_view(row["file"], state["config"]["size"], condition)
        prediction = CLASSES.index(row["predicted"])
        pair[0].imshow(image)
        pair[1].imshow(overlay(model, image, prediction))
        pair[0].set_title(f"{label} · true {row['target']}", fontsize=8)
        pair[1].set_title(f"Pred. {row['predicted']} · {case_confidence(row):.1%}", fontsize=8)
        for ax in pair:
            ax.axis("off")
        records.append({"case": label.lower(), "condition": condition, "confidence": case_confidence(row), **row})
    output = RESULTS / "figures"
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"gradcam.{extension}", dpi=300, facecolor="white")
    plt.close(fig)
    dump_json(RESULTS / "explanations.json", {"seed": seed, "cases": records})
    demo_head = {"architecture": state["config"]["architecture"], "size": state["config"]["size"],
                 "seed": seed, "temperature": state["temperature"],
                 "head": {key: values.tolist() for key, values in state["head"].items()}}
    dump_json(RESULTS.parent / "demo" / "model.json", demo_head)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, default=42)
    explain(cli.parse_args().seed)
