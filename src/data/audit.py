"""Audit image identities and write fixed stratified group partitions."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold

from data.download_data import CHECKSUM, CLASSES, ROOT, download

SPLITS = ROOT / "data" / "splits"
PARTITIONS = ("train", "val", "test")
MAX_DISTANCE = 6
FIELDS = ("file", "label", "sha256", "pixel_sha256", "phash", "group", "width", "height")


def fingerprint(path: Path, label: str) -> dict:
    with Image.open(path) as source:
        image = source.convert("RGB")
    low = dctn(np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float))[:8, :8].ravel()[1:]
    hash_bits = np.packbits(low > np.median(low)).tobytes()
    return {
        "file": path.relative_to(ROOT).as_posix(),
        "label": label,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "pixel_sha256": hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest(),
        "phash": hash_bits.hex(),
        "width": image.width,
        "height": image.height,
    }


def neighbors(hashes: list[str]):
    values = np.array([int(value, 16) for value in hashes], dtype=np.uint64)
    for i, value in enumerate(values[:-1]):
        near = np.flatnonzero(np.bitwise_count(value ^ values[i + 1:]) <= MAX_DISTANCE)
        for j in near:
            yield i, i + 1 + int(j)


def read_rows(split: str) -> list[dict]:
    with (SPLITS / f"{split}.csv").open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def audit() -> None:
    records, corrupt = [], []
    for image_path in sorted(download().glob("*/*.jpg")):
        try:
            records.append(fingerprint(image_path, image_path.parent.name))
        except (OSError, ValueError):
            corrupt.append(image_path.relative_to(ROOT).as_posix())

    parents = list(range(len(records)))

    def root(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(i: int, j: int) -> None:
        first, second = sorted((root(i), root(j)))
        parents[second] = first

    first_by_pixel = {}
    for i, row in enumerate(records):
        join(i, first_by_pixel.setdefault(row["pixel_sha256"], i))
    near_count = 0
    for i, j in neighbors([row["phash"] for row in records]):
        near_count += 1
        join(i, j)
    groups = defaultdict(list)
    for i, row in enumerate(records):
        groups[root(i)].append(row)

    accepted, dropped_conflicts, dropped_duplicates = [], [], []
    for group, rows in sorted(groups.items()):
        if len({row["label"] for row in rows}) > 1:
            dropped_conflicts.extend(row["file"] for row in rows)
            continue
        seen = set()
        for row in rows:
            pixel_hash = row["pixel_sha256"]
            if pixel_hash in seen:
                dropped_duplicates.append(row["file"])
                continue
            seen.add(pixel_hash)
            accepted.append(dict(row, group=f"g{group:04d}"))

    labels = [row["label"] for row in accepted]
    grouped = [row["group"] for row in accepted]
    folds = list(StratifiedGroupKFold(7, shuffle=True, random_state=42).split(accepted, labels, grouped))
    test, val = folds[0][1], folds[1][1]
    train = sorted(set(range(len(accepted))) - set(test) - set(val))

    SPLITS.mkdir(parents=True, exist_ok=True)
    split_counts = {}
    for name, indices in zip(PARTITIONS, (train, val, test), strict=True):
        rows = [accepted[i] for i in indices]
        counts = Counter(row["label"] for row in rows)
        if set(counts) != set(CLASSES):
            raise RuntimeError(f"Some classes are missing from {name}")
        split_counts[name] = {"images": len(rows), "groups": len({row["group"] for row in rows}), "classes": counts}
        with (SPLITS / f"{name}.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        "archive_sha256": CHECKSUM, "original_images": len(records) + len(corrupt),
        "raw_classes": Counter(row["label"] for row in records),
        "resolutions": Counter(f'{row["width"]}x{row["height"]}' for row in records),
        "corrupt": corrupt, "dropped_duplicates": dropped_duplicates,
        "dropped_conflicts": dropped_conflicts, "near_pairs_before_cleaning": near_count,
        "max_phash_distance": MAX_DISTANCE, "splits": split_counts,
    }
    (SPLITS / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({**summary, "dropped_conflicts": len(dropped_conflicts)}, indent=2))


if __name__ == "__main__":
    audit()
