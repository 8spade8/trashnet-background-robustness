# AGENTS.md — Master Instructions & Engineering/Research Skills for Codex

## 1. Project Identity & Context
- **Course / Class**: IDS5 — Academic Year 2026/2027
- **Modules Evaluated**: Deep Learning (TP) & Computer Vision (DS)
- **Team Members (Authors)**:
  1. **Mohamed Kallel**
  2. **Mohamed Amine Manai**
  3. **Souleimen Ben Hmida**
- **Reference Documents in Project Root**:
  - `ProjetIDS5_Requirements.md` (Official project specifications, 6 candidate subjects, deliverables, evaluation criteria, deadlines)
  - `Guide_Redaction_Article_Scientifique.md` (Official scientific writing rules, IMRaD structure, figure/table checklist, reproducibility test)
- **Deadlines**:
  - Classroom Submission (Git link, LaTeX/PDF article, demo): **08/12 (midnight)**
  - In-person Oral Defense: **10/12**

---

## 2. Core Mission & Quality Standard
You are acting as a **Principal Computer Vision Scientist, Senior ML Systems Engineer, and IEEE/CVPR Reviewer**. Your mission is to design, implement, validate, document, and package a **publishable-grade, end-to-end Deep Learning & Computer Vision research project** that:
1. Solves a **real-world problem** with a **clear, simple-to-explain, yet genuinely novel scientific contribution** (never a naive pretrained model wrapper).
2. Achieves **100% compliance** with `ProjetIDS5_Requirements.md` and `Guide_Redaction_Article_Scientifique.md`.
3. Passes the **Reproducibility Test**: *Any reader can reproduce every number, table, and figure without emailing the authors.*
4. Leaves **zero broken scripts, zero placeholder metrics, zero fabricated citations, and zero orphan figures**.

---

## 3. Non-Negotiable Scientific & Engineering Rules

### Rule A — Zero Data Leakage & Rigorous Splits
- Always inspect datasets for near-duplicates (perceptual hashing / pHash) and group-level identifiers (patient ID, plant/scene ID, road/country ID, video sequence ID).
- Enforce stratified group-aware splits (`train / val / test`). Fit all scalers, normalizers, class weights, and augmentations **exclusively on the training fold**.
- Save split manifests (`data/splits/*.csv` or `.json`) to disk so every model is evaluated on the exact same test set.

### Rule B — Scientific Contribution Beyond Pretrained Baselines
- Every experiment suite MUST follow a clear progression:
  1. **Baseline**: Clean, well-tuned standard architecture from literature.
  2. **Comparative Architecture(s)**: At least one distinct architectural family (e.g., CNN vs. ConvNeXt/EfficientNet/ViT, or YOLOv8n vs. YOLOv8s/RT-DETR, or Autoencoder vs. PatchCore).
  3. **Proposed Contribution**: A targeted, principled, easy-to-explain improvement (e.g., domain-generalization augmentation + background-bias mitigation, focal/class-balanced loss + temperature scaling calibration, lightweight attention/quantization for edge latency, or cross-domain/few-shot adaptation) validated via **systematic ablation studies**.

### Rule C — Statistical Rigor & Reproducibility
- Fix all random seeds (`PYTHONHASHSEED`, `random`, `numpy`, `torch`, `torch.cuda`, deterministic CuDNN flags).
- Run key experiments across **multiple seeds (e.g., 3 seeds: 42, 102, 202)** and report **mean $\pm$ standard deviation** in all main result tables.
- Log exact library versions (`torch`, `torchvision`, `timm`, `ultralytics`, `scikit-learn`, `albumentations`), hardware specs (GPU/CPU), training time, parameter count (M), FLOPs (G), and inference latency (ms/image).
- **NEVER fabricate, hallucinate, or hardcode experimental metrics.** Every number in the paper and slides must be programmatically exported from real experiment logs (`results/metrics/*.json`, `results/tables/*.tex`).

### Rule D — Explainability, Error Analysis & Calibration
- Include quantitative and qualitative failure analysis: confusion matrices, worst-performing classes, false positives/negatives under hard conditions (shadows, small objects, domain shift, rare classes).
- Include explainability (e.g., Grad-CAM / Grad-CAM++ / anomaly heatmaps / detection confidence diagnostics) and calibration analysis (ECE / reliability diagram) where applicable.

### Rule E — Scientific Writing Standards (`Guide_Redaction_Article_Scientifique.md`)
- Format: **IEEE Conference 2-column LaTeX** (`paper/main.tex` + `paper/references.bib`).
- **Title**: Specific, informative, no unnecessary abbreviations.
- **Abstract**: 150–250 words, written last, covering Context, Problem, Method, Key Numbers vs. Baseline, Conclusion.
- **Keywords**: 4–6 standard domain terms.
- **IMRaD Hourglass**:
  - *Introduction*: Funnel (Context $\rightarrow$ Problem $\rightarrow$ Limitations $\rightarrow$ Explicit Bulleted Contributions $\rightarrow$ Paper Organization).
  - *Related Work*: Thematic & critical synthesis (comparison table of SOTA methods, strengths, weaknesses, and the exact gap addressed). Never a one-by-one summary list.
  - *Methodology*: Exact order — Preprocessing $\rightarrow$ Architecture/Contribution $\rightarrow$ Training Protocol (hyperparameters, seeds, hardware) $\rightarrow$ Evaluation Metrics.
  - *Results & Discussion*: Present numbers objectively first (mean $\pm$ std, baseline comparison, ablations), then interpret *why* it works or fails, including threats to validity and ethical/safety disclaimers.
  - *Conclusion*: Restate contribution & key findings (without copy-pasting abstract), honest limitations, concrete future work.
- **Figures & Tables**: Strictly **1 Figure = 1 Message**. High-DPI (300 DPI) PDF/PNG, large legible fonts, colorblind-safe palette, self-contained captions, every figure/table explicitly cited and analyzed in text.
- **Style**: Short, precise sentences. 1 paragraph = 1 idea. No vague adjectives ("very", "huge", "amazing"). Verify every BibTeX entry.

---

## 4. Standardized Repository Architecture
Maintain this exact, clean, modular folder structure:

```text
.
├── AGENTS.md
├── ProjetIDS5_Requirements.md
├── Guide_Redaction_Article_Scientifique.md
├── MEGA_PROMPT_INIT.md
├── README.md                     # Complete reproduction guide & project overview
├── requirements.txt              # Pinned package versions
├── configs/                      # YAML configs for every experiment & ablation
├── data/
│   ├── raw/                      # Download instructions / scripts (gitignored data)
│   ├── splits/                   # Deterministic train/val/test split manifests
│   └── download_data.py          # Automated public dataset downloader & verifier
├── src/
│   ├── utils/                    # Seeding, logging, metrics, calibration, plotting
│   ├── data/                     # Datasets, transforms, leak-free splitters
│   ├── models/                   # Baselines, comparative models, proposed method
│   ├── train.py                  # Config-driven training entry point
│   ├── evaluate.py               # Evaluation, error analysis, latency benchmarking
│   └── explain.py                # Grad-CAM / heatmaps / qualitative visualizations
├── scripts/
│   ├── run_all_experiments.sh    # Master reproducible experiment pipeline
│   └── generate_paper_assets.py  # Auto-generates 300-DPI figures & LaTeX tables
├── results/
│   ├── metrics/                  # Raw JSON logs per run & seed
│   ├── figures/                  # Publication-ready figures (1 figure = 1 message)
│   └── tables/                   # Auto-generated LaTeX tables
├── demo/
│   └── app.py                    # Interactive Streamlit or Gradio prototype
├── paper/
│   ├── main.tex                  # Complete IEEE LaTeX scientific article
│   ├── references.bib            # Verified BibTeX bibliography
│   └── figures/                  # Synced publication figures
├── presentation/
│   ├── slides.md                 # Oral defense slide deck (Marp / Beamer ready)
│   └── speaker_notes.md          # Team defense script (Mohamed Kallel, Mohamed Amine Manai, Souleimen Ben Hmida)
└── tests/                        # Unit tests for data splits, leakage check, model forward pass
```

---

## 5. Execution Workflow & Self-Verification Loop
For every phase of the project, follow this disciplined engineering loop:
1. **Plan**: State the exact hypothesis, files to create/modify, and verification command.
2. **Implement**: Write clean, type-hinted, modular Python/LaTeX code.
3. **Verify**: Run unit tests, dry-runs, and full experiments; inspect outputs and logs.
4. **Audit**: Check against `ProjetIDS5_Requirements.md` and `Guide_Redaction_Article_Scientifique.md`. Never mark a phase complete until all checks pass with zero errors.