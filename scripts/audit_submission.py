"""Validate the final package and the chain from logits to submitted results."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from data.download_data import CLASSES, ROOT
from scripts.generate_paper_assets import build, runs_from_disk
from src.data.audit import read_rows
from src.utils.metrics import evaluate_logits


def audit(*, committed: bool = False) -> None:
    runs = runs_from_disk()
    test = read_rows("test")
    labels = np.array([CLASSES.index(row["label"]) for row in test])
    files = [row["file"] for row in test]
    for experiment, seeds in runs.items():
        for run in seeds:
            outcomes = run["conditions"]
            for name, saved in outcomes.items():
                assert [item["file"] for item in saved["items"]] == files
                logits = np.array([item["logits"] for item in saved["items"]], dtype=np.float32)
                reconstructed = evaluate_logits(logits, labels, run["temperature"], files)
                for key in ("accuracy", "macro_f1", "macro_precision", "macro_recall",
                            "ece", "ece_raw", "nll", "nll_raw"):
                    assert np.isclose(saved[key], reconstructed[key], atol=1e-8), (experiment, run["seed"], name, key)
                assert saved["confusion"] == reconstructed["confusion"]
                assert sum(sum(row) for row in saved["confusion"]) == len(test)
                assert saved["per_class"] == reconstructed["per_class"]
                assert saved["items"] == reconstructed["items"]
            assert run["shift_macro_f1"] == (outcomes["pattern"]["macro_f1"] + outcomes["shadow_jpeg"]["macro_f1"]) / 2
    build(check=True)

    paper_dir = ROOT / "paper"
    main = (paper_dir / "main.tex").read_text(encoding="utf-8")
    abstract = (paper_dir / "abstract.tex").read_text(encoding="utf-8")
    bibliography = (paper_dir / "references.bib").read_text(encoding="utf-8")
    labels = set(re.findall(r"\\label\{([^}]+)\}", main))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", main))
    assert labels == refs, (labels - refs, refs - labels)
    cites = {key for group in re.findall(r"\\cite\{([^}]+)\}", main) for key in group.split(",")}
    assert cites == set(re.findall(r"@\w+\{([^,]+),", bibliography))
    for figure in re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", main):
        rendered = paper_dir / "figures" / figure
        assert rendered.read_bytes() == (ROOT / "results" / "figures" / figure).read_bytes()
        assert (ROOT / "results" / "figures" / Path(figure).with_suffix(".png")).is_file()
    for path in re.findall(r"\\input\{([^}]+)\}", main):
        candidate = paper_dir / path
        assert candidate.is_file() or candidate.with_suffix(".tex").is_file()
    assert 150 <= len(abstract.split()) <= 247
    if not committed:
        log = (paper_dir / "main.log").read_text(encoding="utf-8", errors="replace")
        assert not re.search(r"undefined|Overfull \\hbox|^!", log, flags=re.IGNORECASE | re.MULTILINE)
    assert (paper_dir / "main.pdf").read_bytes().startswith(b"%PDF")

    slides_path = ROOT / "presentation" / "slides.md"
    slides = slides_path.read_text(encoding="utf-8")
    assert 12 <= len(re.findall(r"^# ", slides, re.MULTILINE)) <= 15
    assert not re.search(r"\{\{[A-Za-z]+\}\}", slides)
    for path in re.findall(r"!\[[^]]*\]\(([^)]+)\)", slides):
        assert (slides_path.parent / path).is_file()
    assert slides_path.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    print("Verified logits, metric exports, paper references, PDF files, and slide images.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--committed", action="store_true", help="Audit a checkout without a local LaTeX build log")
    audit(committed=parser.parse_args().committed)
