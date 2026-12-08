# Waste classification under background shift

**IDS5 2026/2027** · Mohamed Kallel, Mohamed Amine Manai et Aljane Yassine

How well does a waste classifier hold up when the background changes? This study compares MobileNetV3-Small and ResNet-18 on held-out TrashNet images and isolates the effects of background blending and prediction consistency. The combined intervention improved mean macro-F1 across the two synthetic shifts relative to the MobileNetV3-Small baseline. [Results table](results/tables/comparison.tex)

| Deliverable | Files |
| --- | --- |
| IEEE article | [PDF](paper/main.pdf) · [LaTeX](paper/main.tex) |
| Defense | [Slides PDF](presentation/slides.pdf) · [Marp source](presentation/slides.md) · [Speaker notes](presentation/speaker_notes.md) |
| Research evidence | [Protocol](PROJECT_CHARTER.md) · [Split audit](data/splits/audit.json) · [Per-run metrics](results/metrics/) · [Results summary](results/summary.json) |

## Run the demo

Use PowerShell from the repository root on Windows x86-64 with Python 3.12 and internet access.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m data.download_data
.\.venv\Scripts\python.exe -m streamlit run demo/app.py --server.address 127.0.0.1
~~~

Open the URL printed by Streamlit. Select a held-out sample or upload a JPG, PNG or WebP. Switch between the original, patterned and shadow/JPEG views to compare the prediction, calibrated confidence and Grad-CAM overlay. The first launch downloads the torchvision backbone and loads the bundled seed-42 classifier head. For upload mode only, skip the dataset download.

## Verify the submitted results

Run both checks after setup.

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.audit_submission --committed
~~~

The tests verify the extracted images against the split manifests, check for cross-split duplicates, and exercise both models. The audit recomputes metrics from saved logits, checks the generated LaTeX tables and slide values, and validates document references and assets. GitHub Actions runs these checks on pushes and pull requests.

## Reproduce training and evaluation

Run the full pipeline after installing the dependencies and downloading the dataset.

~~~powershell
.\.venv\Scripts\python.exe -m src.data.audit
.\.venv\Scripts\python.exe -m scripts.run_all_experiments --device cpu
.\.venv\Scripts\python.exe -m src.explain --seed 42
.\.venv\Scripts\python.exe -m scripts.generate_paper_assets
.\.venv\Scripts\python.exe -m scripts.generate_paper_assets --check
~~~

The runner trains and evaluates five [experiment configurations](configs/) with seeds 42, 102 and 202. It overwrites matching run logs. Add `--resume` to skip runs with both a log and a checkpoint when the protocol is unchanged. The following commands run the proposed method with seed 42.

~~~powershell
$env:PYTHONHASHSEED = "42"
.\.venv\Scripts\python.exe -m src.train --experiment proposed --seed 42 --device cpu
.\.venv\Scripts\python.exe -m src.evaluate --experiment proposed --seed 42 --device cpu
~~~

The dependency pins target the measured Windows x86-64 CPU environment. Keep disk space for PyTorch, TrashNet and the feature cache. Raw images, cached features and full checkpoints are generated locally. Timing depends on hardware and system load, and numerical results can vary with the platform or library build.

## Build the article and slides

Install Tectonic, Node.js and a Chromium-based browser. Run the build from the repository root.

~~~powershell
Push-Location paper
tectonic --keep-logs main.tex
Pop-Location
npx --yes @marp-team/marp-cli@4.2.3 --allow-local-files presentation/slides.md --pdf
.\.venv\Scripts\python.exe -m scripts.audit_submission
~~~

With a TeX distribution instead of Tectonic, run `pdflatex main`, `bibtex main` and `pdflatex main` twice more from `paper/`. If Marp cannot find a browser, pass `--browser-path` with the executable path. Edit [the slide template](presentation/slides.template.md) and run `python -m scripts.generate_paper_assets` to refresh the deck source.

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
