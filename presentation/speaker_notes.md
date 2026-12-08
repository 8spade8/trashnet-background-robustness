# IDS5 defense speaker notes

Each speaker has five minutes across two blocks. Open the local Streamlit tab before starting. If the live demo is unavailable, use the paired images and measured result already shown on slide 10.

## Mohamed Kallel · 0:00–3:20 · slides 1–4

- **1 · 0:00–0:35.** Start with one bottle on a plain board and then on a patterned surface. Its material is unchanged. The study measures whether the classifier's decision is stable to that change.
- **2 · 0:35–1:20.** Use the posterboard collection setup to explain why indoor accuracy is insufficient evidence for field use. Present classification of a single item as an explicit scope decision.
- **3 · 1:20–2:30.** Explain how pHash neighbors form connected groups, why conflicting groups are excluded and why a fixed split matters for model comparison. Distinguish resemblance groups from actual item IDs. Point to the small trash class. Source: original TrashNet archive and `data/splits/audit.json`.
- **4 · 2:30–3:20.** Show how each modified image inherits its original label and test assignment. Explain why averaging per-class F1 gives the rare class equal weight. The shadow and compression are a single combined condition.

## Mohamed Amine Manai · 3:20–6:40 · slides 5–8

- **5 · 3:20–4:10.** Explain the blend using one pixel. A mostly white pixel near the edge receives more replacement weight. A richly colored pixel receives little weight. A clear bottle can expose background through the object, which is a limitation of the heuristic.
- **6 · 4:10–5:10.** Explain the matched factorial table. Both views always receive a label loss. In the consistency arms, Jensen–Shannon divergence additionally penalizes disagreement. With background blending off, the second image is a clean reflection. Frozen convolutional features let us compare lightweight heads within a controlled budget. Sources: AugMix, MobileNetV3 and ResNet papers.
- **7 · 5:10–6:05.** Compare both with the baseline first, then with background alone. Read the sign and units of both differences. The strongest accuracy result for an architecture can differ from the strongest robustness result. Explain that the error bars measure training seed variation on the same split.
- **8 · 6:05–6:40.** Pick the largest off-diagonal count and explain the direction. Use the per-class table in the paper for denominators. Avoid treating repeated predictions across seeds as new images.

## Mohamed Kallel · 6:40–8:20 · slides 9–11

- **9 · 6:40–7:20.** In each bin, compare mean confidence to the fraction correct. Calibration only divides logits by one validation-fitted scalar and leaves class rankings intact. Discuss the measured ECE under shift. Source: Guo et al., ICML 2017.
- **10 · 7:20–7:55.** Show how the incorrect case can have high confidence. Explain what the Grad-CAM overlay highlights and its limited spatial resolution. Source: Selvaraju et al., ICCV 2017.
- **11 · 7:55–8:20.** Compare single-thread latencies on this system. The timed forward pass excludes decoding and Grad-CAM. The learned intervention requires no extra model pass.

## Mohamed Amine Manai · 8:20–10:00 · slides 12–13

- **12 · 8:20–9:20.** Load a test example, change the view and check whether the predicted label and confidence move. Compare the two heatmaps if time permits. Explain that the output describes the material classes used in the dataset and does not establish disposal rules.
- **13 · 9:20–10:00.** State the measured shift change and marginal contribution of consistency. Offer a fixed, item-grouped camera study as the experiment needed to test external validity.

## Jury questions

**Why TrashNet rather than TACO?** TrashNet gives a repeatable single-item material task. TACO includes multi-object scenes and a different label hierarchy, which would confound a direct comparison of background effects. A carefully mapped object crop benchmark would be appropriate follow-up.

**How did you check leakage?** Exact file and decoded-pixel hashes are disjoint, and every retained pHash edge belongs to one split. Transitive closure keeps entire near-duplicate clusters together. Different photos of the same physical item can escape pHash, so the result is conditional on the available metadata.

**Why macro F1?** Each material contributes equally. A classifier that misses most trash items can still have reasonable accuracy because trash is less represented.

**What does the Jensen–Shannon term add?** It penalizes a change in the entire predicted distribution between paired views. The comparison between background alone and both estimates its additional effect with the blend active.

**Can seed variation establish significance?** The seeds assess optimization repeatability on one test partition. New item samples or a group bootstrap would quantify a different source of uncertainty.

**Why freeze the backbones?** This lets us isolate the effect of the supervised head and reuse exact features. Joint fine-tuning could improve results or change which cues the network uses and remains an open comparison.

**What does temperature scaling do under shift?** It can improve confidence alignment when clean validation scales transfer. The calibration table reports when they transfer poorly. Accuracy and F1 remain identical because the same positive temperature rescales every logit.

**Can the heatmap verify material identity?** It highlights coarse spatial support for a model score. A material label still requires trusted data, and a separate intervention study is required to establish which visual parts caused the decision.

**How would you deploy it?** First validate the intended camera setting and item separation, confirm error rates for rare materials and examine out-of-distribution rejection. Local recycling eligibility can depend on material composition and contamination that a photo does not show.
