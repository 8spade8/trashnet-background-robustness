"""Run against the verified archive and generated split manifests."""
from collections import Counter
from itertools import combinations

from data.download_data import CLASSES, EXPECTED_IMAGES, ROOT
from src.data.audit import PARTITIONS, fingerprint, neighbors, read_rows


def test_splits_are_disjoint_by_file_hash_and_group():
    splits = {name: read_rows(name) for name in PARTITIONS}
    for name, other in combinations(PARTITIONS, 2):
        for key in ("file", "sha256", "pixel_sha256", "group", "phash"):
            assert {row[key] for row in splits[name]}.isdisjoint(row[key] for row in splits[other])

    rows = [(split, row) for split, partition in splits.items() for row in partition]
    assert len(rows) <= EXPECTED_IMAGES
    for i, j in neighbors([row["phash"] for _, row in rows]):
        assert rows[i][0] == rows[j][0]
        assert rows[i][1]["group"] == rows[j][1]["group"]


def test_manifest_matches_images_and_all_classes_are_represented():
    for name in PARTITIONS:
        rows = read_rows(name)
        assert set(Counter(row["label"] for row in rows)) == set(CLASSES)
        assert len({row["pixel_sha256"] for row in rows}) == len(rows)
        for row in rows:
            actual = fingerprint(ROOT / row["file"], row["label"])
            assert all(str(value) == row[key] for key, value in actual.items())
