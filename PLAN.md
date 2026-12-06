# Project Plan

*Diabetic Retinopathy Severity Grading from Retinal Image* (APTOS 2019)

Each member owns one part. Fill in your own section below and tick items as you go.

| Part | Owner | Status |
|---|---|---|
| Shared setup: data split, preprocessing, metrics | Pinn | Done |
| Zero-shot CLIP (+ preprocessing ablation) | Pinn | In progress |
| Classical baseline: handcrafted features + SVM | _TBD_ | |
| ResNet-50 fine-tuned on raw images | _TBD_ | |
| ResNet-50 + our preprocessing pipeline | _TBD_ | |
| Final comparison and report | Everyone | |

Legend: `[x]` done · `[ ]` to do · *(optional)* nice to have

## Grading criteria coverage

Assuming a team of 4 (4 approaches). Each criterion is worth 5 points.

| # | Criterion (4 persons) | Where in this plan | Status |
|---|---|---|---|
| 1 | Data collection (public dataset) | Phase 1 + [Dataset description](#team-dataset-description) | Mostly done |
| 2 | Review prior methods: **5 papers** | [Literature review](#team-literature-review) | To do |
| 3 | Image processing methods: **3** | Phase 2: crop, Ben Graham, CLAHE + augmentation (flip + rotate) | Done |
| 4 | Model understanding: pipeline + how it works + why | [Model understanding](#team-model-understanding) | To do |
| 5 | Experiments: **baseline + 3 adjustments** | SVM baseline vs ResNet-50 raw vs ResNet-50 + preprocessing vs CLIP zero-shot | In progress |
| 6 | Analysis: advantages + limitations | [Analysis](#team-analysis) | To do |
| 7 | Peer review + Q&A | [Presentation and Q&A](#team-presentation-and-qa) | To do |

---

## Pinn: Preprocessing + Zero-shot CLIP

### Phase 0: Kaggle setup
- [x] Join the APTOS 2019 competition and accept the rules
- [x] Verify phone number on Kaggle (needed for Internet / GPU in notebooks)
- [x] Run notebooks on Kaggle, importing `src/` by cloning this repo

### Phase 1: Shared data split (used by everyone)
Notebook: `notebooks/00_make_splits.ipynb` · Code: `src/data.py`
- [x] Load `train.csv` (3,662 labelled images); the Kaggle test set has no labels, so it is not used
- [x] Stratified train / val / test = 70 / 15 / 15, `seed = 42` → 2,562 / 550 / 550
- [x] Save `splits.csv` (`id_code, diagnosis, split`) and commit it to the repo root
- [x] Class distribution plot (`figures/class_distribution.png`)
- [ ] Tell the team to use `splits.csv` and evaluate on `split == "test"` only

### Phase 2: Preprocessing pipeline
Notebook: `notebooks/01_preprocess.ipynb` · Code: `src/preprocess.py`
- [x] Black-border crop (threshold + bounding box, robust to noisy border pixels)
- [x] Pad to square before resizing, so eyes clipped at the top/bottom are not distorted
- [x] Ben Graham Gaussian-blur background subtraction (`sigma = size / 60`, Ben Graham's original ratio)
- [x] CLAHE on the L channel of LAB
- [x] Circle + fundus mask (removes the bright edge Ben Graham leaves on clipped eyes)
- [x] Flags to switch each step on/off; 4 variants: `raw`, `ben`, `clahe`, `full`
- [x] Tested on synthetic images; checked visually on real images (all grades, 16 random crops)
- [x] Compared Ben Graham sigma values (2 / 3.7 / 7 / 10 / 20) and kept the default 3.7
- [x] Preprocessed all 3,662 images × 4 variants on Kaggle
- [x] Saved the version and shared the `01_preprocess` notebook output with the team
- [ ] Download `figures/preprocessing_steps.png` into the repo for the report
- [x] 4th method for criterion 3: data augmentation `pp.augment` (random horizontal/vertical flip + rotation), on the fly, train split only; tested
- [x] Augmentation figure cell in notebook 01 (`figures/augmentation_examples.png`)
- [ ] Re-run notebook 01 on Kaggle to produce the augmentation figure
- [ ] Tell the ResNet owners to use `pp.augment` in their training data loader (README section 3)
- [ ] *(optional)* Denoising (e.g. median filter, since Ben Graham + CLAHE amplifies noise) as an extra variant
- [ ] Write the "how it works + why" text for each step (Ben Graham = Gaussian low-pass background estimate → subtraction (high-pass) → linear contrast stretch ×4, +128; per channel, so it also normalises camera colour). Count Ben Graham as **one** method and explain its parts

### Phase 3: Zero-shot CLIP
Notebook: `notebooks/02_clip_zeroshot.ipynb` · Code: `src/clip_zeroshot.py`
- [x] Zero-shot classifier with `openai/clip-vit-base-patch32`
- [x] Three prompt sets: `single` (one template), `ensemble` (5 templates averaged), `lesions` (lesion descriptions instead of grade names)
- [x] Experiments A–D: `raw` / `ben` / `clahe` / `full` input on the test split
- [x] Trivial baselines (always grade 0, random by class prior) for reference
- [x] Prompt sensitivity (each template on its own)
- [x] Binary No DR vs DR zero-shot (accuracy, F1, AUC)
- [x] Linear probe on CLIP features (not zero-shot, for analysis)
- [x] Failure-case figure
- [x] Notebook tested end-to-end locally (real CLIP, synthetic images)
- [x] Push `src/metrics.py` and `src/clip_zeroshot.py` to GitHub
- [ ] Run the notebook on Kaggle (GPU) on the real data
- [ ] *(optional)* Larger model `openai/clip-vit-large-patch14`
- [ ] *(optional)* BiomedCLIP, a CLIP trained on medical images
- [ ] *(optional)* Ben Graham with sigma 7 if the `ben` / `full` variants hurt CLIP

### Phase 4: Evaluation
Code: `src/metrics.py` (shared with the team)
- [x] `evaluate(y_true, y_pred)` → accuracy, macro-F1, QWK
- [x] `plot_confusion(...)` → confusion matrix with counts and row %
- [ ] Results table for A–D (`clip_zeroshot_results.csv`)
- [ ] Confusion matrices (`figures/clip_confusion.png`)

### Phase 5: Analysis and report
- [ ] Which grades CLIP is biased towards (confusion matrix, prediction counts)
- [ ] Does preprocessing help or hurt CLIP, and why (Ben Graham output is far from CLIP's training images)
- [ ] Prompt sensitivity and binary results
- [ ] Linear probe vs zero-shot: is the bottleneck the image features or the text prompts?
- [ ] Report sections: Method (preprocessing + prompts), Results (tables + CMs), Discussion (failure cases)

---

## _TBD_: Classical baseline (handcrafted texture/color features + SVM)

*Owner: fill in your plan and checklist.*

- [ ] Use `splits.csv` (train / val / test)
- [ ] Features: …
- [ ] SVM training and tuning: …
- [ ] Evaluate on the test split with `src/metrics.py`
- [ ] Analysis: …

---

## _TBD_: ResNet-50 fine-tuned on raw images

*Owner: fill in your plan and checklist.*

- [ ] Use `splits.csv` (train / val / test)
- [ ] Input: `raw` variant from the `01_preprocess` output (crop + resize only), or the original images
- [ ] Training setup: …
- [ ] Evaluate on the test split with `src/metrics.py`
- [ ] Analysis: …

---

## _TBD_: ResNet-50 + preprocessing pipeline

*Owner: fill in your plan and checklist.*

- [ ] Use `splits.csv` (train / val / test)
- [ ] Input: `full` variant (or `ben` / `clahe`) from the `01_preprocess` output
- [ ] Same training setup as the raw ResNet-50, so the only difference is the preprocessing
- [ ] Evaluate on the test split with `src/metrics.py`
- [ ] Analysis: …

---

## Team: Dataset description
*Criterion 1*

- [x] Public dataset: APTOS 2019 Blindness Detection (Kaggle), 3,662 labelled fundus images, grades 0–4
- [x] Class distribution figure (`figures/class_distribution.png`)
- [ ] Short text for the report: source (Aravind Eye Hospital, India, via Kaggle), labelling scale (ICDR 0–4), image sizes from many cameras (1050×1050 to 3216×2136), class imbalance (grade 0 ≈ 49 %), why the Kaggle test set is not used, our 70/15/15 split
- [ ] Example images of each grade

---

## Team: Literature review
*Criterion 2: at least 5 papers closely related to our work. Each member reviews the papers behind their own method.*

For each paper: problem, method, dataset, main result, and how it relates to our project.

| # | Paper | Related to | Reviewer | Done |
|---|---|---|---|---|
| 1 | Radford et al., 2021. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP) | CLIP zero-shot | Pinn | [ ] |
| 2 | Graham, 2015. *Kaggle Diabetic Retinopathy Detection competition report* | Preprocessing | Pinn | [ ] |
| 3 | Gulshan et al., 2016. *Development and Validation of a Deep Learning Algorithm for Detection of Diabetic Retinopathy in Retinal Fundus Photographs*, JAMA | ResNet / deep learning for DR | _TBD_ | [ ] |
| 4 | He et al., 2016. *Deep Residual Learning for Image Recognition* (ResNet) | ResNet-50 | _TBD_ | [ ] |
| 5 | A handcrafted features + SVM paper for DR grading (owner to choose) | Classical baseline | _TBD_ | [ ] |

Other candidates:
- Zuiderveld, 1994. *Contrast Limited Adaptive Histogram Equalization*, Graphics Gems IV (CLAHE)
- Silva-Rodríguez et al., 2023. **FLAIR**: a CLIP-style foundation model for fundus images, with zero-shot results (very close to our CLIP part)
- Zhou et al., 2023. **RETFound**: a foundation model for retinal images, Nature
- Zhang et al., 2023. **BiomedCLIP**: CLIP trained on biomedical image–text pairs

- [ ] Check every reference (authors, year, venue) before citing
- [ ] Related-work section in the report: 1 paragraph per paper + how our work differs

---

## Team: Model understanding
*Criterion 4: pipeline + how it works + why we need it. Each member writes their own method, with a pipeline diagram.*

- [ ] **Overall pipeline diagram**: image → preprocessing → method (SVM / ResNet-50 / CLIP) → grade 0–4 → metrics
- [ ] **Preprocessing** (Pinn): each step, what it does and why (uneven lighting, different cameras, small lesions)
- [ ] **CLIP zero-shot** (Pinn): image encoder + text encoder, contrastive pre-training on 400M image–caption pairs, classification by cosine similarity between the image and each grade's prompt; why: needs no labelled retinal images
- [ ] **SVM baseline** (_TBD_): which texture/colour features, why they relate to DR lesions, how the SVM separates the classes
- [ ] **ResNet-50** (_TBD_): residual blocks, ImageNet pre-training, fine-tuning; why transfer learning on a small dataset
- [ ] **ResNet-50 + preprocessing** (_TBD_): same model, and what we expect the preprocessing to change

---

## Team: Experiments and comparison
*Criterion 5: baseline + 3 adjustments.*

- [ ] One results table: all four methods × accuracy / macro-F1 / QWK on the same test split (550 images)
- [ ] Confusion matrix for each method
- [ ] Trivial baselines in the table for reference (always grade 0, random by class prior)
- [ ] Preprocessing ablation: raw vs ben vs clahe vs full (CLIP done in notebook 02; ResNet if time allows)

---

## Team: Analysis
*Criterion 6: advantages + limitations of every method.*

- [ ] Comparison table across methods:

| | SVM | ResNet-50 raw | ResNet-50 + prep | CLIP zero-shot |
|---|---|---|---|---|
| Accuracy / macro-F1 / QWK | | | | |
| Needs labelled data | | | | No |
| Training time | | | | None |
| Inference time | | | | |
| Interpretability | | | | |
| Sensitivity to preprocessing | | | | |
| Main failure cases | | | | |

- [ ] Advantages and limitations of each method (one paragraph each)
- [ ] Which grades are hardest for every method (usually 1 Mild and 3 Severe, the smallest classes)
- [ ] Did preprocessing help the CNN? Did it help or hurt CLIP? Why?
- [ ] Limitations of the study: one dataset, small test set (550), label noise, 224×224 resolution may hide microaneurysms

---

## Team: Presentation and Q&A
*Criterion 7: peer review + Q&A.*

- [ ] Report
- [ ] Slides: problem → dataset → preprocessing → 4 methods → results → analysis → conclusion
- [ ] Rehearse, and decide who presents which part
- [ ] Prepare answers to likely questions:
  - Why use QWK and macro-F1 and not only accuracy?
  - How does the split prevent data leakage? Why is preprocessing before splitting safe?
  - Why does CLIP zero-shot perform poorly on fundus images?
  - Does preprocessing really help? What does the ablation show?
  - Why Ben Graham's sigma = size / 60? What changes with a larger sigma?
  - Why ResNet-50 and not a newer model?
  - How would the results change with a medical CLIP (FLAIR, BiomedCLIP)?
- [ ] Peer review of other groups, if required: read their work and prepare questions/feedback
