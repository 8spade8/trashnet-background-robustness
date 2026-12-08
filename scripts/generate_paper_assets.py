"""Build publication assets from the complete fixed matrix and checked split audit."""
import argparse
import json
import re
import shutil
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data.download_data import CLASSES, ROOT
from src.data.audit import SPLITS
from src.data.images import CONDITIONS
from src.utils.runtime import EXPERIMENTS, METRICS, RESULTS, SEEDS, dump_json, load_config, sha256

LABELS = {"mobile": "MobileNetV3-S", "resnet": "ResNet-18", "background": "Background",
          "consistency": "Consistency", "proposed": "Combined"}
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
ARTICLE = ROOT / "paper"
BLUE, ORANGE = "#0072B2", "#D55E00"


def runs_from_disk() -> dict:
    complete = {}
    hashes = {split: sha256(SPLITS / f"{split}.csv") for split in ("train", "val", "test")}
    for experiment in EXPERIMENTS:
        complete[experiment] = []
        config = load_config(experiment)
        for seed in SEEDS:
            path = METRICS / f"{experiment}-{seed}.json"
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["config"] != config or row["seed"] != seed or row["split_sha256"] != hashes:
                raise ValueError(f"Unexpected protocol in {path.name}")
            complete[experiment].append(row)
    return complete


def as_tex(values: list[float], scale: float = 100, digits: int = 1) -> str:
    return f"{scale * mean(values):.{digits}f}" + r"\,$\pm$\," + f"{scale * stdev(values):.{digits}f}"


def as_text(values: list[float], scale: float = 100, digits: int = 1) -> str:
    return f"{scale * mean(values):.{digits}f} ± {scale * stdev(values):.{digits}f}"


def command(name: str, text: str) -> str:
    return rf"\newcommand{{\{name}}}{{{text}}}"


def table(columns: str, header: list[str], rows: list[list[str]]) -> str:
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def bold(text: str, active: bool) -> str:
    return rf"\textbf{{{text}}}" if active else text


def charts(runs: dict, audit: dict) -> None:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white", "pdf.fonttype": 42})

    def save(fig, name):
        for extension in ("png", "pdf"):
            fig.savefig(FIGURES / f"{name}.{extension}", dpi=300)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.35), layout="constrained")
    x = np.arange(len(CLASSES))
    for offset, (name, color) in enumerate(zip(("train", "val", "test"), (BLUE, "#009E73", ORANGE), strict=True)):
        ax.bar(x + (offset - 1) * .25, [audit["splits"][name]["classes"][label] for label in CLASSES],
               width=.24, label={"train": "Train", "val": "Validation", "test": "Test"}[name], color=color)
    ax.set_xticks(x, [label.title() for label in CLASSES])
    ax.set_ylabel("Number of images")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    save(fig, "class_distribution")

    fig, ax = plt.subplots(figsize=(3.43, 3.4), layout="constrained")
    counts = np.sum([run["conditions"]["pattern"]["confusion"] for run in runs["proposed"]], axis=0)
    by_class = counts / counts.sum(axis=1, keepdims=True)
    view = ax.imshow(by_class, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(x, CLASSES, rotation=45, ha="right")
    ax.set_yticks(x, CLASSES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for i in x:
        for j in x:
            ax.text(j, i, f"{by_class[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if by_class[i, j] > .56 else "#14374b")
    fig.colorbar(view, ax=ax, fraction=.039, pad=.04, format=matplotlib.ticker.PercentFormatter(1, decimals=0))
    save(fig, "confusion")

    fig, ax = plt.subplots(figsize=(3.43, 3.05), layout="constrained")
    ax.plot((0, 1), (0, 1), ":", color="#565b60", label="Perfect calibration")
    outcomes = runs["proposed"][0]["conditions"]["pattern"]
    for key, label, color, marker in (("reliability_raw", "Raw", ORANGE, "s"), ("reliability", "Calibrated", BLUE, "o")):
        bins = [b for b in outcomes[key] if b["count"]]
        ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], marker=marker,
                ms=3.5, label=label, color=color)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted confidence", ylabel="Observed accuracy")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    save(fig, "reliability")


def expand(template: str, values: dict) -> str:
    return re.sub(r"\{\{([A-Za-z]+)\}\}", lambda match: str(values[match[1]]), template)


def build(check: bool) -> None:
    runs = runs_from_disk()
    audit = json.loads((SPLITS / "audit.json").read_text(encoding="utf-8"))
    explain = json.loads((RESULTS / "explanations.json").read_text(encoding="utf-8"))
    fingerprint = {f"{name}-{seed}": sha256(METRICS / f"{name}-{seed}.json") for name in EXPERIMENTS for seed in SEEDS}
    selected = runs["proposed"]
    baseline = runs["mobile"]
    comparison = {
        name: [[r["conditions"]["clean"]["accuracy"] for r in experiment],
               *[[r["conditions"][condition]["macro_f1"] for r in experiment] for condition in CONDITIONS],
               [r["shift_macro_f1"] for r in experiment]]
        for name, experiment in runs.items()
    }
    maxima = [max(round(mean(row[i]) * 100, 1) for row in comparison.values()) for i in range(5)]

    metric_rows = [
        [LABELS[name], *(bold(as_tex(values), round(mean(values) * 100, 1) == maxima[i])
                         for i, values in enumerate(row))]
        for name, row in comparison.items()
    ]
    calibration_rows = []
    for condition in CONDITIONS:
        vectors = [[r["conditions"][condition][key] for r in selected] for key in ("ece_raw", "ece", "nll_raw", "nll")]
        entries = [as_tex(vector, 100 if i < 2 else 1, 1 if i < 2 else 3) for i, vector in enumerate(vectors)]
        for start in (0, 2):
            index = start + int(mean(vectors[start + 1]) < mean(vectors[start]))
            entries[index] = bold(entries[index], True)
        calibration_rows.append([{"clean": "Clean", "pattern": "Pattern", "shadow_jpeg": "Shadow"}[condition], *entries])
    class_rows = []
    class_metrics = {
        label: [[run["conditions"]["pattern"]["per_class"][label][metric] for run in selected]
                for metric in ("precision", "sensitivity", "f1")]
        for label in CLASSES
    }
    class_maxima = [max(round(mean(row[i]) * 100, 1) for row in class_metrics.values()) for i in range(3)]
    for label in CLASSES:
        support = selected[0]["conditions"]["pattern"]["per_class"][label]["support"]
        class_rows.append([label.title(), str(support),
                           *(bold(as_tex(series), round(mean(series) * 100, 1) == class_maxima[i])
                             for i, series in enumerate(class_metrics[label]))])

    compute_counts = {name: [row["compute"] for row in runs[name]] for name in ("mobile", "resnet", "proposed")}
    compute_values = {
        name: [f"{rows[0]['parameters'] / 1e6:.3f}", f"{rows[0]['macs'] / 1e6:.1f}",
               as_tex([row["cpu_median_ms"] for row in rows], 1, 2),
               as_tex([row["head_fit_s"] for row in runs[name]], 1, 2)]
        for name, rows in compute_counts.items()
    }
    minima = [min(float(row[i].split("\\")[0]) for row in compute_values.values()) for i in range(4)]
    compute_rows = [[LABELS[name], *(bold(cell, float(cell.split("\\")[0]) == minima[i])
                                     for i, cell in enumerate(row))] for name, row in compute_values.items()]

    deltas = [a["shift_macro_f1"] - b["shift_macro_f1"] for a, b in zip(selected, baseline, strict=True)]
    conditional = [a["shift_macro_f1"] - b["shift_macro_f1"] for a, b in zip(selected, runs["background"], strict=True)]
    interactions = [ab["shift_macro_f1"] - a["shift_macro_f1"] - b["shift_macro_f1"] + base["shift_macro_f1"]
                    for ab, a, b, base in zip(selected, runs["background"], runs["consistency"], baseline, strict=True)]
    clean_deltas = [a["conditions"]["clean"]["macro_f1"] - b["conditions"]["clean"]["macro_f1"]
                    for a, b in zip(selected, baseline, strict=True)]
    worst = min(CLASSES, key=lambda label: mean(r["conditions"]["pattern"]["per_class"][label]["f1"] for r in selected))
    pooled = np.sum([run["conditions"]["pattern"]["confusion"] for run in selected], axis=0)
    wrong = pooled.copy()
    np.fill_diagonal(wrong, 0)
    truth_idx, predicted_idx = np.unravel_index(wrong.argmax(), wrong.shape)
    failure = explain["cases"][1]
    corresponding = next(item for item in selected[0]["conditions"]["pattern"]["items"] if item["file"] == failure["file"])
    if failure["confidence"] != corresponding["probabilities"][CLASSES.index(corresponding["predicted"])]:
        raise ValueError("Grad-CAM case confidence is stale")
    env = selected[0]["environment"]

    def score(name, column):
        return as_text(comparison[name][column])

    def tex_score(name, column):
        return as_tex(comparison[name][column])

    def change(value):
        return "gain" if value >= 0 else "loss"

    best_shift = max(comparison, key=lambda name: mean(comparison[name][4]))
    best_clean = max(comparison, key=lambda name: mean(comparison[name][1]))
    values = {
        "TrainCount": audit["splits"]["train"]["images"], "ValCount": audit["splits"]["val"]["images"],
        "TestCount": audit["splits"]["test"]["images"], "OriginalCount": audit["original_images"],
        "ConflictCount": len(audit["dropped_conflicts"]), "NearPairs": audit["near_pairs_before_cleaning"],
        "TrashCount": audit["splits"]["test"]["classes"]["trash"],
        "MobileShift": score("mobile", 4), "BothShift": score("proposed", 4),
        "BothClean": score("proposed", 1), "MobileClean": score("mobile", 1),
        "BestShift": LABELS[best_shift], "BestClean": LABELS[best_clean],
        "ShiftDelta": f"{mean(deltas) * 100:+.2f}", "CleanDelta": f"{mean(clean_deltas) * 100:+.2f}",
        "CondDelta": f"{mean(conditional) * 100:+.2f}", "FactorialInteraction": f"{mean(interactions) * 100:+.2f}",
        "WorstClass": worst, "ConfusedTrue": CLASSES[truth_idx], "ConfusedPredicted": CLASSES[predicted_idx],
        "ConfusedCount": int(wrong[truth_idx, predicted_idx]),
        "FailureConfidence": f"{100 * failure['confidence']:.1f}", "FailureTrue": failure["target"],
        "FailurePredicted": failure["predicted"],
        "PatternRawECE": as_text([r["conditions"]["pattern"]["ece_raw"] for r in selected]),
        "PatternECE": as_text([r["conditions"]["pattern"]["ece"] for r in selected]),
        "MobileLatency": as_text([row["cpu_median_ms"] for row in compute_counts["mobile"]], 1, 2),
        "ResNetLatency": as_text([row["cpu_median_ms"] for row in compute_counts["resnet"]], 1, 2),
        "MobileMACs": compute_values["mobile"][1], "ResNetMACs": compute_values["resnet"][1],
        "SlideResults": "\n".join("| " + " | ".join([LABELS[name], *(score(name, i) for i in (1, 2, 3, 4))]) + " |"
                                  for name in EXPERIMENTS),
    }
    tex = values | {
        "MobileShift": tex_score("mobile", 4), "BothShift": tex_score("proposed", 4),
        "BothClean": tex_score("proposed", 1), "MobileClean": tex_score("mobile", 1),
        "ShiftDeltaSpread": as_tex(deltas, 100, 2), "CleanDeltaSpread": as_tex(clean_deltas, 100, 2),
        "CondDeltaSpread": as_tex(conditional, 100, 2), "InteractionSpread": as_tex(interactions, 100, 2),
        "ShiftChange": change(mean(deltas)), "CleanChange": change(mean(clean_deltas)),
        "TorchVersion": env["packages"]["torch"], "VisionVersion": env["packages"]["torchvision"],
        "SklearnVersion": env["packages"]["scikit-learn"], "PythonVersion": env["python"], "Processor": env["cpu"],
        "MobileFeatureTime": f"{baseline[0]['train_feature_s']:.1f}",
        "ResNetFeatureTime": f"{runs['resnet'][0]['train_feature_s']:.1f}",
        "ReferenceAccuracy": f"{100 * mean(comparison['mobile'][0]):.1f}",
    }
    tex.pop("SlideResults")
    macros = "% Generated from the fixed run logs.\n" + "\n".join(command(key, str(item).replace("±", r"$\pm$"))
                                                                  for key, item in tex.items()) + "\n"
    slides_path = ROOT / "presentation" / "slides.md"
    slides = expand((slides_path.with_name("slides.template.md")).read_text(encoding="utf-8"), values)
    summary = {"source_metrics_sha256": fingerprint, "counts": audit["splits"], "statistics": values}
    macros_path = TABLES / "numbers.tex"
    summary_path = RESULTS / "summary.json"
    tables = {
        "comparison.tex": table("@{}lrrrrr@{}", ["Variant", "Acc.", "Clean", "Pattern", "Shadow", "Shift avg."], metric_rows),
        "calibration.tex": table("@{}lrrrr@{}", ["Test view", "ECE raw", "ECE cal.", "NLL raw", "NLL cal."], calibration_rows),
        "per_class.tex": table("@{}lrrrr@{}", ["Class", "$n$", "Precision", "Recall", "F1"], class_rows),
        "compute.tex": table("@{}lrrrr@{}", ["Variant", "Param. M", "MAC M", "CPU ms", "Fit s"], compute_rows),
    }
    if check:
        assert slides_path.read_text(encoding="utf-8") == slides
        assert macros_path.read_text(encoding="utf-8") == macros
        assert json.loads(summary_path.read_text(encoding="utf-8")) == summary
        for name, body in tables.items():
            assert (TABLES / name).read_text(encoding="utf-8") == body
        print("Verified slide values, LaTeX macros, and result tables against the 15 result logs.")
        return

    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, body in tables.items():
        (TABLES / name).write_text(body, encoding="utf-8")
    charts(runs, audit)
    for name in ("confusion", "reliability", "gradcam"):
        shutil.copyfile(FIGURES / f"{name}.pdf", ARTICLE / "figures" / f"{name}.pdf")
    macros_path.write_text(macros, encoding="utf-8")
    slides_path.write_text(slides, encoding="utf-8")
    dump_json(summary_path, summary)
    print("Exported article tables, publication figures, and the measured slide values.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    build(cli.parse_args().check)
