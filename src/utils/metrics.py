"""Classification measures and validation-only scalar calibration."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from data.download_data import CLASSES


def negative_log_likelihood(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    scaled = logits / temperature
    return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(labels)), labels]))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    fit = minimize_scalar(lambda log_t: negative_log_likelihood(logits, labels, np.exp(log_t)),
                          bounds=(-3, 3), method="bounded")
    if not fit.success:
        raise RuntimeError(f"Calibration failed: {fit.message}")
    return float(np.exp(fit.x))


def reliability(probabilities: np.ndarray, labels: np.ndarray, bins: int = 10) -> tuple[float, list[dict]]:
    confidences = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    bucket = np.minimum((bins * confidences).astype(int), bins - 1)
    rows = []
    error = 0.0
    for index in range(bins):
        mask = bucket == index
        count = int(mask.sum())
        confidence = float(confidences[mask].mean()) if count else None
        accuracy = float(correct[mask].mean()) if count else None
        if count:
            error += count / len(labels) * abs(confidence - accuracy)
        rows.append({"low": index / bins, "high": (index + 1) / bins, "count": count,
                     "confidence": confidence, "accuracy": accuracy})
    return float(error), rows


def evaluate_logits(logits: np.ndarray, labels: np.ndarray, temperature: float, files: list[str]) -> dict:
    raw = softmax(logits, axis=1)
    calibrated = softmax(logits / temperature, axis=1)
    predictions = calibrated.argmax(axis=1)
    ids = range(len(CLASSES))
    p, r, f1, n = precision_recall_fscore_support(labels, predictions, labels=list(ids), zero_division=0)
    ece_raw, bins_raw = reliability(raw, labels)
    ece, bins = reliability(calibrated, labels)
    return {
        "accuracy": accuracy_score(labels, predictions), "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()), "macro_f1": float(f1.mean()), "ece_raw": ece_raw, "ece": ece,
        "nll_raw": negative_log_likelihood(logits, labels, 1),
        "nll": negative_log_likelihood(logits, labels, temperature),
        "confusion": confusion_matrix(labels, predictions, labels=list(ids)).tolist(),
        "per_class": {c: {"precision": p[i], "sensitivity": r[i], "f1": f1[i], "support": int(n[i])}
                      for i, c in enumerate(CLASSES)},
        "reliability_raw": bins_raw, "reliability": bins,
        "items": [{"file": file, "target": CLASSES[y], "predicted": CLASSES[pred],
                   "probabilities": prob.tolist(), "logits": logit.tolist()}
                  for file, y, pred, prob, logit in zip(files, labels, predictions, calibrated, logits, strict=True)],
    }
