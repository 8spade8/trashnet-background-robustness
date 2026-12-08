---
marp: true
theme: default
size: 16:9
paginate: true
style: |
  section { font-family: "Aptos", "Arial", sans-serif; padding: 62px 82px; color: #152e3a; background: #f7faf8; font-size: 31px; }
  h1 { font-size: 54px; color: #073849; margin-bottom: 24px; letter-spacing: -1px; }
  h2 { color: #0e625c; }
  section.cover { background: #073849; color: #e7f6ef; }
  section.cover h1 { color: white; font-size: 66px; max-width: 1000px; margin-bottom: 30px; line-height: 1.06; }
  section.cover strong { color: #a5e4cd; }
  section.cover p { margin-bottom: 24px; }
  section.evidence { font-size: 25px; }
  section.visual table { display: table; width: 100%; table-layout: fixed; }
  section.visual th:first-child, section.visual td:first-child { width: 48%; }
  section.visual td img { display: block; width: 100%; height: auto; max-height: 375px; object-fit: contain; margin: 0 auto; }
  table { font-size: .88em; }
  th { background: #d8eee8; }
  blockquote { border-left-color: #0e625c; color: #16464c; }
  img { background: transparent; }
---
<!-- _class: cover -->
<!-- _paginate: false -->

**IDS5 · Computer Vision and Deep Learning**

# Can a waste classifier ignore the background?

Background perturbation and prediction consistency on TrashNet

Mohamed Kallel · Mohamed Amine Manai · Souleimen Ben Hmida  
Academic year 2026/2027

---

# A model trained on white posterboard faces new backgrounds

- Material labels should stay stable when the photo background changes.
- A classifier can confuse the shape or contrast of an item with cues from its surroundings.
- We test whether changing likely background pixels during training improves robustness.

> Task · one item, six material categories.

---

<!-- _class: evidence -->

# Similar photographs stay together

![w:685](../results/figures/class_distribution.png)

**1788 train · 358 validation · 358 test.** We excluded 23 images from perceptual groups with conflicting labels.

---

# Each test photo has three views

| Original | Patterned background | Shadow and JPEG |
|---|---|---|
| The resized TrashNet photo | An unseen checker pattern blended into bright, neutral regions | A synthetic shadow followed by JPEG compression |

Each view keeps the same test label. Our primary metric averages macro F1 across the two shifted views.

---

# Blend new backgrounds into bright, neutral regions

1. Identify candidate pixels by high brightness and low color saturation.
2. Give more weight to pixels farther from the center.
3. Blend in a randomly shaded color field.

The blend uses no mask annotation. Bright packaging and glass highlights can also change.

---

# One ablation for each training choice

| MobileNetV3 arm | Background blend | Prediction consistency |
|---|:---:|:---:|
| Baseline | — | — |
| Background only | ✓ | — |
| Consistency only | — | ✓ |
| Combined | ✓ | ✓ |

**Architecture comparison:** a ResNet-18 baseline under the same linear-head protocol. All five arms use three seeds on fixed partitions.

---

<!-- _class: evidence -->

# Combined led on mean shifted macro F1

| Variant | Clean | Pattern | Shadow + JPEG | Shift average |
|---|---:|---:|---:|---:|
| MobileNetV3-S | 80.1 ± 1.0 | 65.3 ± 0.5 | 57.9 ± 0.2 | 61.6 ± 0.3 |
| ResNet-18 | 79.0 ± 3.1 | 62.7 ± 1.5 | 61.3 ± 1.5 | 62.0 ± 1.0 |
| Background | 80.4 ± 0.4 | 68.4 ± 0.6 | 60.0 ± 2.3 | 64.2 ± 1.3 |
| Consistency | 79.9 ± 0.9 | 64.6 ± 0.7 | 58.3 ± 0.5 | 61.5 ± 0.6 |
| Combined | 80.6 ± 0.1 | 69.9 ± 1.8 | 60.7 ± 1.0 | 65.3 ± 1.2 |

Macro F1 in percent, mean ± sample standard deviation.  
The combined arm changed shifted macro F1 by **+3.73 points** and clean macro F1 by **+0.47 points** versus MobileNetV3-Small.

---

<!-- _class: evidence visual -->

# paper → cardboard was the most frequent mix-up

| Patterned test view | Findings |
|---|---|
| ![w:300](../results/figures/confusion.png) | **38** such predictions pooled across seeds. **trash** had the lowest class F1. Each seed evaluated the same images. |

---

<!-- _class: evidence visual -->

# Shifted confidence still needs scrutiny

| Patterned test view | Three-seed ECE |
|---|---|
| ![w:320](../results/figures/reliability.png) | **Raw** · 7.0 ± 0.4 pp. **Scaled** · 5.1 ± 0.6 pp. The temperature came from clean validation images. The curve shows seed 42. |

---

<!-- _class: evidence visual -->

# A wrong prediction can still be confident

| Seed 42 · patterned inputs | Highest-confidence error |
|---|---|
| ![w:290](../results/figures/gradcam.png) | An image labeled **paper** was predicted as **cardboard** with **99.2%** calibrated confidence. The map shows positive spatial support for the chosen class. |

---

# MobileNetV3-Small used fewer operations

| Backbone | MACs per image | CPU forward pass |
|---|---:|---:|
| MobileNetV3-Small | 18.2 M | 11.81 ± 4.75 ms |
| ResNet-18 | 592.2 M | 85.97 ± 53.88 ms |

Forward latency is the mean ± SD of seed-run medians at batch one. The combined arm adds no inference layers.

---

# Live demo

1. Open a held-out sample and confirm its dataset label.
2. Switch between the original and patterned view of the same item.
3. Read the predicted class, calibrated confidence and Grad-CAM.

One item per photo. The prototype does not determine local disposal rules.

---

# What the experiment established

- The combined method changed shifted macro F1 by **+3.73 points** on the two controlled shifts.
- Adding consistency after background blending changed that score by **+1.11 points**.
- The next test needs new photos of known items across real backgrounds and camera conditions.

**Questions**
