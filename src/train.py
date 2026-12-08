"""Fit the linear head and calibrate it using the fixed validation partition."""
import argparse
from time import perf_counter

from sklearn.metrics import f1_score
import torch
from torch.nn import functional as F

from data.download_data import CLASSES
from src.data.features import feature_matrix
from src.models.classifier import WasteClassifier
from src.utils.metrics import fit_temperature
from src.utils.runtime import CHECKPOINTS, EXPERIMENTS, device_for, load_config, metadata, save_torch, seed_everything


def js_loss(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    a = logits_a.log_softmax(dim=1)
    b = logits_b.log_softmax(dim=1)
    mixture = torch.logaddexp(a, b) - 0.6931471805599453
    return (0.5 * (a.exp() * (a - mixture) + b.exp() * (b - mixture))).sum(dim=1).mean()


def train(experiment: str, seed: int, setting: str) -> None:
    config = load_config(experiment)
    seed_everything(seed, config["cpu_threads"])
    device = device_for(setting)
    model = WasteClassifier(config["architecture"]).to(device)
    train_data, train_extract_s = feature_matrix("train", config, model, device)
    validation, val_extract_s = feature_matrix("val", config, model, device)
    x, labels = train_data["features"].to(device), train_data["labels"].to(device)
    val = validation["features"][:, 0].to(device)
    val_labels = validation["labels"].numpy()
    head = model.head
    optimizer = torch.optim.AdamW(head.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    best = -1.0
    history = []
    start = perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        epoch_losses = []
        for indices in torch.randperm(len(x), generator=generator).split(config["batch_size"]):
            views = torch.randint(2, x.shape[1], (len(indices),), generator=generator) if config["background"] else 1
            shifts = x[indices, views]
            truth = labels[indices]
            logits_a, logits_b = head(x[indices, 0]), head(shifts)
            loss = 0.5 * (F.cross_entropy(logits_a, truth) + F.cross_entropy(logits_b, truth))
            if config["consistency"]:
                loss += config["consistency"] * js_loss(logits_a, logits_b)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()) * len(indices))
        with torch.no_grad():
            val_logits = head(val).cpu()
        score = f1_score(val_labels, val_logits.argmax(dim=1).numpy(), average="macro",
                         labels=list(range(len(CLASSES))), zero_division=0)
        history.append({"epoch": epoch, "train_loss": sum(epoch_losses) / len(x), "validation_macro_f1": score})
        if score > best:
            best = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            best_logits = val_logits.numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    fit_s = perf_counter() - start
    temperature = fit_temperature(best_logits, val_labels)
    payload = {
        "head": best_state, "config": config, "seed": seed, "temperature": temperature,
        "best_epoch": best_epoch, "best_validation_macro_f1": best, "history": history,
        "head_fit_s": fit_s, "train_feature_s": train_extract_s, "val_feature_s": val_extract_s,
        "environment": metadata(device),
    }
    save_torch(CHECKPOINTS / f"{experiment}-{seed}.pt", payload)
    print(f"{experiment}/{seed}: validation macro F1 {best:.4f}, epoch {best_epoch}, head fit {fit_s:.2f}s", flush=True)


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser()
    cli.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    cli.add_argument("--seed", type=int, required=True, choices=(42, 102, 202))
    cli.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    return cli


if __name__ == "__main__":
    args = parser().parse_args()
    train(args.experiment, args.seed, args.device)
