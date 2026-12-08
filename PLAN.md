# Project Plan

*Diabetic Retinopathy Severity Grading from Retinal Image* (APTOS 2019)

Each member owns one part. Fill in your own section below and tick items as you go.

| Part | Owner | Status |
|---|---|---|
| 1. Classical baseline: handcrafted texture/colour features + SVM | Ice | Validation complete, test pending |
| 2. Fine-tuned ResNet-50 (Deep Learning M1) | Kittichot | Done |
| 3. CNN, a different architecture (Deep Learning M2) | Liger | Done |
| 4. Zero-shot CLIP + preprocessing | Pinn | In progress |
| Shared setup: data split, preprocessing, augmentation, metrics (part of 4) | Pinn | Done |
| Final comparison and report | Everyone | |

**Experimental design: we compare models, not preprocessing.** Every model uses the same preprocessed images (crop → Ben Graham → CLAHE → mask, in `aptos_224/<id_code>.png`) and the same test split, so differences in the results come from the model.

Comparisons this gives us (criterion 5):
- Classical (SVM) vs Deep Learning (ResNet-50, CNN)
- Deep Learning M1 (ResNet-50) vs Deep Learning M2 (CNN)
- Deep Learning vs Zero-shot (CLIP)

Legend: `[x]` done · `[ ]` to do · *(optional)* nice to have

## Grading criteria coverage

Assuming a team of 4 (4 approaches). Each criterion is worth 5 points.

| # | Criterion (4 persons) | Where in this plan | Status |
|---|---|---|---|
| 1 | Data collection (public dataset) | Phase 1 + [Dataset description](#team-dataset-description) | Mostly done |
| 2 | Review prior methods: **5 papers** | [Literature review](#team-literature-review) | To do |
| 3 | Image processing methods: **3** | Phase 2: crop, Ben Graham, CLAHE + augmentation (flip + rotate) | Done |
| 4 | Model understanding: pipeline + how it works + why | [Model understanding](#team-model-understanding) | To do |
| 5 | Experiments: **baseline + 3 adjustments** | SVM baseline vs ResNet-50 vs CNN vs CLIP zero-shot, all on the same preprocessed images | In progress |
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
- [x] One pipeline for every model: `pp.preprocess(img)`; `pp.preprocess_steps(img)` gives each intermediate step for the before/after figure
- [x] Tested on synthetic images; checked visually on real images (all grades, 16 random crops)
- [x] Compared Ben Graham sigma values (2 / 3.7 / 7 / 10 / 20) and kept the default 3.7
- [x] Preprocessed all 3,662 images on Kaggle and shared the `01_preprocess` notebook output with the team
- [ ] Re-run notebook 01 (Save Version) with the single-pipeline code: output becomes `aptos_224/<id_code>.png` (the old output had 4 sub-folders)
- [ ] Download `figures/preprocessing_steps.png` into the repo for the report
- [x] 4th method for criterion 3: data augmentation `augment` in `src/augment.py` (random horizontal/vertical flip + rotation), on the fly, train split only; tested
- [x] Augmentation figure cell in notebook 01 (`figures/augmentation_examples.png`, produced by the re-run above)
- [ ] Tell the ResNet-50 and CNN owners to use `src/augment.py` in their training data loader (README section 3)
- [ ] *(optional)* Denoising step (e.g. median filter, since Ben Graham + CLAHE amplifies noise); if added, it goes into the one pipeline and everyone re-uses the new images
- [ ] Write the "how it works + why" text for each step (Ben Graham = Gaussian low-pass background estimate → subtraction (high-pass) → linear contrast stretch ×4, +128; per channel, so it also normalises camera colour). Count Ben Graham as **one** method and explain its parts

### Phase 3: Zero-shot CLIP
Notebook: `notebooks/02_clip_zeroshot.ipynb` · Code: `src/clip_zeroshot.py`
- [x] Zero-shot classifier with `openai/clip-vit-base-patch32`
- [x] Three prompt sets: `single` (one template), `ensemble` (5 templates averaged), `lesions` (lesion descriptions instead of grade names)
- [x] Input: the preprocessed images, test split (same as every other model)
- [x] Trivial baselines (always grade 0, random by class prior) for reference
- [x] Prompt sensitivity (each template on its own)
- [x] Binary No DR vs DR zero-shot (accuracy, F1, AUC)
- [x] Linear probe on CLIP features (not zero-shot, for analysis)
- [x] Failure-case figure
- [x] Notebook tested end-to-end locally (real CLIP, synthetic images)
- [x] Push `src/metrics.py` and `src/clip_zeroshot.py` to GitHub
- [x] Run the notebook on Kaggle (GPU T4) on the real data; outputs in `CLIP-result/`
- [x] Larger model `openai/clip-vit-large-patch14` (section 7)
- [x] Section 7 improvements, every setting chosen on **val QWK** and scored once on test: TTA (embedding averaged over 8 flips / 90° rotations), label-free calibration (subtract each grade's mean score over the unlabelled train images), ordinal decoding (expected grade), linear probe grid (standardised features, C ∈ {0.01, 0.1, 1, 10}, class weights)
- [ ] *(optional)* BiomedCLIP, a CLIP trained on medical images

### Phase 4: Evaluation
Code: `src/metrics.py` (shared with the team)
- [x] `evaluate(y_true, y_pred)` → accuracy, macro precision, macro recall, macro-F1, QWK
- [x] `plot_confusion(...)` → confusion matrix with counts and row %
- [x] Results table: 3 prompt sets + trivial baselines (`CLIP-result/clip_zeroshot_results.csv`)
- [x] Confusion matrices (`CLIP-result/figures/clip_confusion.png`, `clip_improved_*.png`)
- [x] Test results (550 images, one run; precision, recall, F1 macro-averaged):

  | Method | Accuracy | Precision | Recall | F1 | QWK |
  |---|---|---|---|---|---|
  | Always grade 0 | 0.493 | 0.099 | 0.200 | 0.132 | 0.000 |
  | Random (class prior) | 0.307 | 0.190 | 0.192 | 0.190 | 0.048 |
  | Zero-shot B/32, single prompt | 0.491 | 0.287 | 0.326 | 0.281 | 0.476 |
  | Zero-shot B/32, ensemble prompts | 0.536 | 0.293 | 0.336 | 0.279 | 0.556 |
  | Zero-shot B/32, lesion prompts | 0.162 | 0.274 | 0.223 | 0.144 | −0.033 |
  | **Zero-shot L/14, best on val** (TTA, single prompt, calibrated) | 0.509 | 0.330 | 0.400 | 0.314 | **0.630** |
  | Linear probe B/32 (C=1, balanced, section 5) | 0.667 | 0.514 | 0.563 | 0.514 | 0.731 |
  | Linear probe B/32, best on val (TTA, C=0.01, balanced, expected grade) | 0.709 | 0.674 | 0.617 | 0.558 | 0.873 |
  | **Linear probe L/14, best on val** (no TTA, C=0.01, expected grade) | **0.773** | 0.669 | 0.611 | **0.597** | 0.866 |

- [x] What helped (best val QWK of each option, `clip_improvement_val_grid.csv`):
  - Linear probe: expected-grade decoding (+0.02 QWK over argmax for both models), L/14 over B/32 (0.901 vs 0.877), strong regularisation (C = 0.01 best). TTA helps B/32 (+0.02) but not L/14
  - Zero-shot: L/14 + calibration is the only big gain (val QWK 0.675 vs 0.518 for B/32); calibration hurts B/32 (0.518 → 0.410) and L/14 without calibration is worse than B/32 (0.213). TTA +0.04–0.08. Expected-grade decoding fails for zero-shot (QWK ≈ 0–0.11) because CLIP's scores are too flat for the mean grade to be meaningful

### Phase 5: Analysis and report
- [ ] Which grades CLIP is biased towards (confusion matrix, prediction counts)
- [ ] Why zero-shot is hard here: few fundus photos in CLIP's training data, and the preprocessed images look unlike natural photos
- [ ] Prompt sensitivity and binary results
- [ ] Linear probe vs zero-shot: is the bottleneck the image features or the text prompts?
- [ ] Report sections: Method (preprocessing + prompts), Results (tables + CMs), Discussion (failure cases)

---

## Ice: 1. Classical baseline (handcrafted texture/colour features + SVM)

Notebook: [05_classical_baseline.ipynb](notebooks/05_classical_baseline.ipynb), run on Kaggle CPU.

- [x] Use the shared `splits.csv` and the unaugmented 224×224 `aptos_224` files from `01_preprocess`. The saved Kaggle run verified all 3,662 image IDs, with 2,562 for training and 550 each for validation and test.
- [x] Extract features inside the fundus: 32 Lab chroma histogram bins, 28 rotation-invariant uniform LBP bins from the green channel at radii 1 and 2, and 6,084 green-channel HOG values for oriented edges. The local contrast descriptor adds 24 summaries of bright and dark green-channel responses using morphological filters at 3, 7, and 15 pixels. Vessels and imaging artifacts can contribute to those responses. [Local contrast precedent](https://doi.org/10.1186/1471-2415-14-126)
- [x] Fit feature scaling on training only. Standardise each feature and divide each block by the square root of its width. Compare linear SVMs using `C ∈ {0.1, 1, 10}`. Try RBF on the best linear feature set with the same `C` grid and `gamma ∈ {scale, 0.1, 10}`. Check class balancing once on the best SVM. Rank by validation QWK, with macro-F1 as the tiebreaker.
- [x] Select the unweighted RBF SVM with `C=10` and `gamma="scale"`. It uses 84 values per image from Lab, LBP, and local contrast. The SVM learns pairwise decision boundaries between grades, and the RBF kernel allows nonlinear boundaries in descriptor space.

| Configuration | Accuracy | Macro precision | Macro recall | Macro-F1 | QWK |
|---|---:|---:|---:|---:|---:|
| Lab + LBP, linear SVM | 0.7382 | 0.5283 | 0.4336 | 0.4231 | 0.7220 |
| Local contrast only, linear SVM | 0.7073 | 0.5472 | 0.3943 | 0.3770 | 0.6750 |
| Lab + LBP + local contrast, linear SVM | 0.7764 | 0.6352 | 0.5223 | 0.5394 | 0.7812 |
| **Lab + LBP + local contrast, RBF SVM** | **0.7582** | **0.5842** | **0.5275** | **0.5436** | **0.7822** |

All rows are from the 550-image **validation split**. Local contrast added 0.0592 QWK to the Lab + LBP linear model. RBF added about 0.001 QWK and had lower accuracy than the linear model with the same features. Class balancing lowered validation QWK to 0.7713. The selected SVM fit took 0.354 s on Kaggle CPU after feature extraction.

- [ ] Score the selected configuration on the 550-image test split. Add the five test metrics, per-grade results, and confusion matrix from the final notebook cell.

---

## Kittichot: 2. Fine-tuned ResNet-50 (Deep Learning M1)

Notebook: `notebooks/04_resnet50.ipynb` (run on Kaggle, GPU T4)

- [x] Use `splits.csv`: train on `train`, early stopping / tuning on `val`, report on `test` only
- [x] Input: preprocessed images from the `01_preprocess` output (`aptos_224/<id_code>.png`), ImageNet mean/std normalisation
- [x] Augmentation on the train split: `src.augment.augment` (random h/v flip + rotation ±180°), new draw every epoch
- [x] Training setup:
  - torchvision ResNet-50 with ImageNet weights (`IMAGENET1K_V2`); `fc` replaced by a new 2048 → 5 layer; 23.5 M parameters
  - Phase 1 (5 epochs): backbone frozen, train only the new head, AdamW lr 1e-3
  - Phase 2 (up to 25 epochs): everything trainable, AdamW lr 1e-4, cosine decay per batch; weight decay 1e-4 in both phases
  - Plain cross-entropy (no class weights, no class-balanced sampler), batch 32, mixed precision
  - Model selection and early stopping on **val QWK** (patience 7); the test split is used once, at the end
  - Why: two phases so the random head does not damage the pre-trained features in the first steps; AdamW 1e-4 + cosine and plain CE follow what worked for ResNet-50 / CNNs on APTOS and EyePACS in the papers below
- [x] Evaluate on the test split with `src/metrics.py`, **3 seeds (42, 43, 44), mean ± SD**:

  | Loss | Accuracy | Macro-F1 | QWK |
  |---|---|---|---|
  | **Plain CE (main result)** | **0.792 ± 0.014** | **0.613 ± 0.019** | **0.861 ± 0.008** |
  | CE + inverse-frequency class weights (ablation) | 0.753 ± 0.020 | 0.586 ± 0.019 | 0.842 ± 0.019 |

  Per seed (plain CE): QWK 0.864 / 0.866 / 0.852; val QWK 0.892 / 0.878 / 0.878. Training 4–7 min per seed (early stopping at epoch 14–28), inference ≈ 2.7 ms/image on GPU (excluding the first, cold-cache pass).
  A first single-seed run with the same settings gave test QWK 0.845 (seed 42): GPU non-determinism (`cudnn.benchmark`, mixed precision), so single-run differences of ~0.02 are noise. Report the 3-seed mean.
- [x] Per grade (plain CE, seed 42, test recall): No DR 97 %, Mild 48 %, Moderate 75 %, Severe 41 %, Proliferative 48 %. Most errors are between neighbouring grades (73 % of errors are off by one grade in the first run), which is why QWK is high while macro-F1 is lower
- [x] Figures (Kaggle output): `figures/resnet50_confusion.png`, `resnet50_training_curves.png`, `resnet50_failures_gradcam.png` (Grad-CAM on `layer4` for the worst errors)
- [x] Analysis:
  - **Failure cases**: severe grades are under-graded. In the first run's confusion matrix 41 % of Severe and 36 % of Proliferative images were predicted as Moderate; Mild was split between No DR (30 %) and Moderate (32 %). For screening (referable = grade ≥ 2) the model missed 28 of 223 referable eyes (sensitivity ≈ 87 %)
  - **Class weights do not help**: lower on every metric for all three seeds (QWK −0.005 to −0.030). They raise Severe recall (41 % → 59 %) but at the cost of Moderate recall (75 % → 57 %, the second-largest class), and Proliferative recall even drops (48 % → 39 %). Same direction as Şahin (2026), where plain CE was as good as or better than rebalanced losses on APTOS
  - **Overfitting**: train loss keeps falling (to ≈ 0.07) while val QWK plateaus after ~epoch 14; early stopping on val QWK handles it. Val QWK is ~0.02 above test QWK, expected when the epoch is chosen on val
  - **Limitations**: 224×224 input (Huang et al. 2023 report +6 % QWK from 224 → 512 for ResNet-50 on EyePACS, so small lesions like microaneurysms may be lost); small test set (29 Severe, 44 Proliferative images), 95 % bootstrap CI for QWK ≈ ±0.04 on a single run
- [x] Comparison with the CNN (M2):

  | | ResNet-50 (fine-tuned) | CNN from scratch |
  |---|---|---|
  | QWK | 0.861 ± 0.008 (3 seeds) | 0.818 ± 0.011 (3 runs) |
  | Macro-F1 | 0.613 ± 0.019 | 0.533 ± 0.013 |
  | Accuracy | 0.792 ± 0.014 | 0.743 ± 0.007 |
  | Parameters | 23.5 M | 11.1 M |
  | Training time (Kaggle GPU) | 4–7 min | 12.1 min |
  | Inference | ≈ 2.7 ms/image | 2.1 ms/image |

  ResNet-50 is better on every metric with twice the parameters but less training time, because the pre-trained features converge in ~15–25 epochs. Both models under-grade Severe / Proliferative as Moderate. Caveat: the two setups differ in more than the architecture (pre-training, optimiser, and the CNN uses √inverse-frequency class weights), so the gap is "pre-trained ResNet-50 recipe vs from-scratch CNN recipe", not architecture alone; our class-weight ablation suggests the weights alone could cost the CNN ~0.02 QWK
- [ ] Literature review: He et al., 2016 (ResNet). Related papers used for the setup: Huang et al., 2023, *Identifying the Key Components in ResNet-50 for Diabetic Retinopathy Grading from Fundus Images* (Diagnostics); Şahin, 2026, *A Fair Evaluation of Lightweight CNNs and Ordinal Regression for Diabetic Retinopathy Grading* (APTOS, class balancing); Fang et al., 2023, *Does progress on ImageNet transfer to real-world datasets?* (ResNet-50 on APTOS); Raghu et al., 2019, *Transfusion* (NeurIPS, transfer learning for medical imaging). Check every reference before citing
- [ ] Model understanding text + pipeline figure (residual blocks, pre-training, fine-tuning)

---

## Liger: 3. CNN, a different architecture (Deep Learning M2)

Notebook: `notebooks/03_cnn.ipynb`

- [x] Architecture: CNN trained **from scratch** following Pratt et al. (2016): 10 conv layers, 3×3, in pairs (32, 32, 64, 64, 128, 128, 256, 256, 512, 512, as in Fig. 2 of the paper), BatchNorm, LeakyReLU, max-pooling after each pair, flatten → FC 256 → 5 grades; 11.1 M parameters. Why: a plain CNN without pre-training, the counterpart of the fine-tuned ResNet-50 (from scratch vs transfer learning). Differences from the paper (224×224 input, fewer poolings, smaller dense head, …) are listed in the notebook
- [x] Use `splits.csv`: train on `train`, early stopping / tuning on `val`, report on `test` only
- [x] Input: preprocessed images from the `01_preprocess` output (same images as every other model)
- [x] Augmentation on the train split: `src/augment.py`
- [x] Training setup: SGD + Nesterov momentum, lr 0.005 with a 3-epoch warm-up, ÷10 when val QWK stalls, weight decay 5e-4, dropout 0.5, class-weighted cross-entropy (square root of the inverse class frequency), batch 32, up to 40 epochs; the best epoch by val QWK is kept
- [x] Evaluate on the test split with `src/metrics.py`, mean ± SD of 3 runs with the same settings (GPU non-determinism): **accuracy 0.743 ± 0.007, precision 0.594 ± 0.033, recall 0.521 ± 0.012, macro-F1 0.533 ± 0.013, QWK 0.818 ± 0.011** (precision, recall and F1 macro-averaged). Per run QWK 0.820 / 0.828 / 0.806; val QWK 0.838 / 0.838 / 0.822 at epochs 35 / 26 / 38; training ≈ 12.1 min, inference ≈ 2.1 ms/image (Kaggle GPU)
- [x] Per grade (test recall, mean of 3 runs): No DR 97 %, Mild 40 %, Moderate 70 %, Severe 26 %, Proliferative 27 %; 52–66 % of Severe and 43–52 % of Proliferative images are predicted as Moderate
- [ ] Analysis: comparison with ResNet-50 (accuracy, number of parameters, training time), once its results are in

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
| 3 | He et al., 2016. *Deep Residual Learning for Image Recognition* (ResNet) | ResNet-50 | Kittichot | [ ] |
| 4 | Pratt et al., 2016. *Convolutional Neural Networks for Diabetic Retinopathy*, MIUA 2016 (Procedia Computer Science) | CNN | Liger | [ ] |
| 5 | [Berbar, 2022. *Features extraction using encoded local binary pattern for detection and grading diabetic retinopathy*](https://doi.org/10.1007/s13755-022-00181-z) | Classical baseline | Ice | [x] |

Berbar (2022) used green-channel uniform LBP features with SVM and CNN classifiers on EyePACS and Messidor-2. The study demonstrates that LBP features can help distinguish grouped severity grades. Our baseline pools LBP over the fundus and grades five classes on the fixed APTOS split.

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

- [ ] **Overall pipeline diagram**: image → preprocessing → method (SVM / ResNet-50 / CNN / CLIP) → grade 0–4 → metrics
- [ ] **Preprocessing + augmentation** (Pinn): each step, what it does and why (uneven lighting, different cameras, small lesions, small training set)
- [ ] **CLIP zero-shot** (Pinn): image encoder + text encoder, contrastive pre-training on 400M image–caption pairs, classification by cosine similarity between the image and each grade's prompt; why: needs no labelled retinal images
- [x] **SVM baseline** (Ice): fundus descriptors, training-only scaling, and nonlinear grade boundaries are described in the classical baseline section.
- [ ] **ResNet-50** (Kittichot): residual blocks, ImageNet pre-training, fine-tuning; why transfer learning on a small dataset
- [ ] **CNN** (Liger): the chosen architecture, how it differs from ResNet-50, and why it was chosen

---

## Team: Experiments and comparison
*Criterion 5: baseline + 3 adjustments.*

- [ ] One results table: all four methods × accuracy / macro-F1 / QWK on the same test split (550 images)
- [ ] Confusion matrix for each method
- [ ] Trivial baselines in the table for reference (always grade 0, random by class prior)
- [ ] Check before comparing: every method used the same preprocessed images, `splits.csv`, and `src/metrics.py`

---

## Team: Analysis
*Criterion 6: advantages + limitations of every method.*

- [ ] Comparison table across methods:

| | SVM | ResNet-50 | CNN | CLIP zero-shot |
|---|---|---|---|---|
| Test accuracy / macro-F1 / QWK | Pending test evaluation | 0.792 / 0.613 / 0.861 (mean of 3 seeds) | 0.743 / 0.533 / 0.818 (mean of 3 runs) | Zero-shot: 0.536 / 0.279 / 0.556 (B/32), 0.509 / 0.314 / 0.630 (L/14 calibrated). Linear probe L/14: 0.773 / 0.597 / 0.866 |
| Needs labelled data | Yes | Yes (+ ImageNet pre-training) | Yes | No (zero-shot), yes for the linear probe |
| Training time | 0.354 s for selected fit after feature extraction (CPU) | 4–7 min (GPU) | 12 min (GPU) | None |
| Inference time | | ≈ 2.7 ms/image (GPU) | 2.1 ms/image (GPU) | |
| Interpretability | Handcrafted descriptors capture colour, texture, and local contrast | Grad-CAM on `layer4` (qualitative) | | |
| Model size (parameters) | RBF SVM with 84 input features | 23.5 M | 11.1 M | |
| Main failure cases | Pending test predictions | Severe / Proliferative → Moderate; Mild → No DR / Moderate | Severe / Proliferative → Moderate; Mild ↔ Moderate | |

- [ ] Advantages and limitations of each method (one paragraph each)
- [ ] Which grades are hardest for every method (usually 1 Mild and 3 Severe, the smallest classes)
- [ ] ResNet-50 vs CNN: what does the architecture change (accuracy, size, training time)?
- [ ] Trained (SVM, ResNet-50, CNN) vs zero-shot (CLIP): what labelled data buys us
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
  - Why preprocess every image, and what does each step do? (show the before/after figure)
  - Why compare models on the same preprocessed images, and not compare raw vs preprocessed?
  - Why Ben Graham's sigma = size / 60? What changes with a larger sigma?
  - Why ResNet-50 and not a newer model? Why this second CNN?
  - Why does augmentation (flip + rotate) not change the label?
  - How would the results change with a medical CLIP (FLAIR, BiomedCLIP)?
- [ ] Peer review of other groups, if required: read their work and prepare questions/feedback
