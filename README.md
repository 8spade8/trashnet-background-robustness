# Waste classification under background shift

**IDS5 2026/2027** · Mohamed Kallel, Mohamed Amine Manai, Souleimen Ben Hmida

This project measures how changing the background of an isolated item affects material classification. It compares MobileNetV3-Small and ResNet-18 and tests a soft background blend and a prediction consistency loss in a factorial experiment. See the [research protocol](PROJECT_CHARTER.md), [article](paper/main.pdf), [defense slides](presentation/slides.pdf), [Marp source](presentation/slides.md) and [speaker notes](presentation/speaker_notes.md).

## Reproduce on Windows

From the repository root, with Python 3.12 and internet access:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m data.download_data
python -m src.data.audit
python -m pytest tests/ -q
python -m scripts.run_all_experiments --device cpu
python -m src.explain --seed 42
python -m scripts.generate_paper_assets
python -m scripts.generate_paper_assets --check
```

If PowerShell blocks activation, call `.\.venv\Scripts\python.exe` in place of `python`. On Linux or macOS activate using `source .venv/bin/activate`. The requirements lock targets the measured Windows x86-64 CPU run. Use an equivalent PyTorch/torchvision pair from your platform's distributor if local wheel names differ. Backbone weights download from PyTorch on first use. Drive space for Torch, cached features and the dataset is required. The CUDA build is optional and was outside the available host disk budget.

For an unchanged configuration, add `--resume` to skip finished logs and checkpoints. A fresh run without this option overwrites the matching result logs. For an individual configuration in PowerShell:

```powershell
$env:PYTHONHASHSEED = "42"
python -m src.train --experiment proposed --seed 42 --device cpu
python -m src.evaluate --experiment proposed --seed 42 --device cpu
```

Commits include metric logs, the split manifests and a compact seed-42 demo head. Raw images, cached features and local training checkpoints stay out of Git. Repeating the split and the training on the pinned software produces the reported protocol. Latency and extraction timing depend on hardware and process load. Other hardware and builds can introduce small numeric differences.

## Prototype

```powershell
python -m data.download_data
python -m streamlit run demo/app.py --server.address 127.0.0.1
```

Use a held-out sample or upload a JPG, PNG or WebP. Compare the original, patterned and shadow-compressed views. The app displays model latency, class probabilities and Grad-CAM. On the first launch, torchvision retrieves MobileNetV3-Small weights. If the local archive is absent, upload mode still works. The app is for research and assumes one item per image.

## Article and slides

From the repository root:

```powershell
Push-Location paper
tectonic --keep-logs main.tex
Pop-Location
npx --yes @marp-team/marp-cli@4.2.3 --allow-local-files presentation/slides.md --pdf
python -m scripts.audit_submission
```

With a TeX distribution instead of Tectonic, run `pdflatex main`, `bibtex main` and `pdflatex main` twice more from `paper/`. Use Marp's VS Code preview to present the Markdown file. If Marp cannot find a browser, set its `--browser-path`. The uncompiled slide template records the source of the deck's measured values.

## Evidence and scope

- [Split audit](data/splits/audit.json) records file counts, dimensions, corrupt files, class frequencies and near-duplicate handling. Known similarity groups have no split overlap. TrashNet does not include physical-item or capture-session IDs.
- [Metrics](results/metrics/) contain per-seed, per-view predictions and logits, training traces, hardware versions, and compute measurements. [Summary](results/summary.json) and the paper tables are generated directly from them.
- The shifted test set uses synthetic changes to held-out TrashNet photos. The evidence covers those shifts and the six TrashNet classes.
- Dataset credit: [Yang and Thung, Classification of Trash for Recyclability Status](https://cs229.stanford.edu/proj2016/report/ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf) and the [TrashNet archive](https://github.com/garythung/trashnet).

### Pretrained files

The CPU runs used the torchvision ImageNet V1 checkpoints below. Full SHA-256 digests are listed so the input weights can be verified independently.

| Backbone | Official file | SHA-256 |
|---|---|---|
| MobileNetV3-Small | [mobilenet_v3_small-047dcff4.pth](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) | `047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f` |
| ResNet-18 | [resnet18-f37072fd.pth](https://download.pytorch.org/models/resnet18-f37072fd.pth) | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
