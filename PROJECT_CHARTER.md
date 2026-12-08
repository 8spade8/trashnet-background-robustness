# IDS5 project charter

**Subject 3** · Mohamed Kallel, Mohamed Amine Manai, Souleimen Ben Hmida · 2026/2027

**Title** — Background perturbation and prediction consistency for image-based waste classification on TrashNet

## Subject selection

Scores are a planning judgment on a 1–5 scale. All five criteria have equal weight. Compute assumes one RTX 3050 laptop and a CPU fallback.

| Subject | Impact and clarity | Novelty potential | Dataset accessibility and cleanliness | Compute feasibility | Demo clarity | Total | Main experimental constraint |
|---|---:|---:|---:|---:|---:|---:|---|
| 1. Road damage | 5 | 4 | 3 | 2 | 5 | 19 | RDD2022 object detection adds training and scene-grouping cost. |
| 2. Plant disease | 5 | 5 | 3 | 3 | 5 | 21 | PlantVillage and PlantDoc require a verified label intersection and cross-source audit. |
| 3. Waste sorting | 5 | 4 | 5 | 5 | 5 | **24** | Small plain-background TrashNet archive. Object identifiers are unavailable. |
| 4. Industrial defects | 4 | 5 | 4 | 3 | 5 | 21 | MVTec AD offers masks. Per-pixel few-shot benchmarking costs more compute and reporting time. |
| 5. Fire and smoke | 5 | 4 | 3 | 2 | 5 | 19 | Scene-level grouping and reliable early-warning validation depend on provenance and sequences. |
| 6. Skin lesions | 5 | 4 | 3 | 3 | 4 | 19 | Public HAM10000 groups repeat images by lesion. Reliable patient grouping requires additional metadata. |

Dataset sources are listed in [the course brief](ProjetIDS5_Requirements.md). The [original TrashNet repository](https://github.com/garythung/trashnet) documents six material categories and controlled photography.

## Hypothesis and contribution

Can a lightweight classifier retain its clean performance while becoming less sensitive to changes in appearance behind isolated waste objects? We test two interventions for a frozen ImageNet MobileNetV3-Small with a learned classification head. A soft bright-neutral pixel heuristic and a spatial centrality prior weight replacement with a procedurally shaded background. Cross-entropy supervises both views in the augmentation arm. A symmetric Jensen–Shannon loss between clean and altered class distributions supplies the second intervention. The contribution is the controlled combination and its factorial test on TrashNet. It does not require segmentation labels or additional image sources.

## Frozen protocol

- One versioned TrashNet archive. Verify SHA-256, decode RGB images, log dimensions and counts, collapse same-pixel duplicates, drop conflicting groups, and enforce that every pHash neighbor at Hamming distance at most 6 stays in the same connected component. Retain original dimensions and file IDs in the manifests. Use folds 0 and 1 of seeded seven-fold stratified group splitting for test and validation respectively. Physical objects and capture sessions lack identifiers, so grouping is based on image similarity.
- Seed split generation with 42. Hold the split fixed across model seeds 42, 102 and 202. Freeze backbone weights and running statistics. Compare MobileNetV3-Small and ResNet-18 under the same head procedure. ImageNet normalization is a fixed part of pretrained inference.
- Optimize linear heads with AdamW on 128 × 128 inputs. Fixed protocol in `configs/common.yaml`. Four procedural textures per training image use only training data. The consistency-only arm pairs clean horizontal reflections with their originals to test consistency without the background intervention. For its supervision the same clean reflection pairs are used by the baseline.
- Full factorial on MobileNetV3-Small: plain, background only, consistency only, background + consistency. ResNet-18 supplies a separate architecture comparison. Three seeds give fifteen fitted heads.
- Score clean, held-out patterned background, and a mixed shadow/JPEG corruption. Disjoint deterministic test perturbations share the test labels. Primary endpoint is the mean of the two shifted macro-F1 scores. Also report clean accuracy, macro precision/recall/F1, per-class metrics, confusion, NLL, ECE and reliability with clean-validation temperature scaling. Report training cost, parameter/MAC counts and median CPU latency at batch one. Show Grad-CAM on a correct and a failed shifted example. Report sample standard deviation across seeds.
- The benchmark measures controlled sensitivity. New camera sites, different object arrangements and actual municipal sorting decisions require separate evaluation.

**Verification** · Run the dataset audit and `pytest tests/`, run all fifteen configurations, regenerate publication assets from metrics, then inspect the paper and defense deck.
