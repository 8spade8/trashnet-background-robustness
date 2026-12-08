"""Evaluate fixed clean and shifted test views, and benchmark single-image CPU forward."""
from statistics import median
from time import perf_counter_ns

import torch

from src.data.audit import SPLITS, read_rows
from src.data.features import feature_matrix
from src.data.images import CONDITIONS
from src.models.classifier import WasteClassifier, macs
from src.train import parser
from src.utils.metrics import evaluate_logits
from src.utils.runtime import CHECKPOINTS, METRICS, device_for, dump_json, seed_everything, sha256


def load_model(experiment: str, seed: int, device: torch.device) -> tuple[WasteClassifier, dict]:
    state = torch.load(CHECKPOINTS / f"{experiment}-{seed}.pt", map_location="cpu", weights_only=True)
    model = WasteClassifier(state["config"]["architecture"])
    model.head.load_state_dict(state["head"])
    return model.to(device), state


def benchmark(model: WasteClassifier, config: dict) -> dict:
    torch.set_num_threads(config["benchmark_threads"])
    model.cpu()
    image = torch.zeros((1, 3, config["size"], config["size"]))
    with torch.inference_mode():
        for _ in range(12):
            model(image)
        timings = []
        for _ in range(config["benchmark_repeats"]):
            start = perf_counter_ns()
            model(image)
            timings.append((perf_counter_ns() - start) / 1e6)
    cost = macs(model, image)
    return {"cpu_median_ms": median(timings), "cpu_forward_ms": timings, "macs": cost,
            "conv_linear_flops": 2 * cost, "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.head.parameters())}


def evaluate(experiment: str, seed: int, setting: str) -> None:
    device = device_for(setting)
    model, state = load_model(experiment, seed, device)
    config = state["config"]
    seed_everything(seed, config["cpu_threads"])
    test, elapsed = feature_matrix("test", config, model, device)
    with torch.inference_mode():
        logits = model.head(test["features"].to(device)).cpu().numpy()
    labels = test["labels"].numpy()
    files = [row["file"] for row in read_rows("test")]
    outcomes = {condition: evaluate_logits(logits[:, i], labels, state["temperature"], files)
                for i, condition in enumerate(CONDITIONS)}
    result = {k: v for k, v in state.items() if k != "head"}
    result.update({"conditions": outcomes, "shift_macro_f1": (outcomes["pattern"]["macro_f1"] + outcomes["shadow_jpeg"]["macro_f1"]) / 2,
                   "test_feature_s": elapsed, "compute": benchmark(model, config),
                   "split_sha256": {split: sha256(SPLITS / f"{split}.csv") for split in ("train", "val", "test")}})
    dump_json(METRICS / f"{experiment}-{seed}.json", result)
    print(f"{experiment}/{seed}: clean macro F1 {outcomes['clean']['macro_f1']:.4f}; "
          f"shift mean macro F1 {result['shift_macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    args = parser().parse_args()
    evaluate(args.experiment, args.seed, args.device)
