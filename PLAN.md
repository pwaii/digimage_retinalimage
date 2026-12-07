# Project Plan

*Diabetic Retinopathy Severity Grading from Retinal Image* (APTOS 2019)

Each member owns one part. Fill in your own section below and tick items as you go.

| Part | Owner | Status |
|---|---|---|
| 1. Classical baseline: handcrafted texture/colour features + SVM | _TBD_ | |
| 2. Fine-tuned ResNet-50 (Deep Learning M1) | _TBD_ | |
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
- [ ] Run the notebook on Kaggle (GPU) on the real data
- [ ] *(optional)* Larger model `openai/clip-vit-large-patch14`
- [ ] *(optional)* BiomedCLIP, a CLIP trained on medical images

### Phase 4: Evaluation
Code: `src/metrics.py` (shared with the team)
- [x] `evaluate(y_true, y_pred)` → accuracy, macro-F1, QWK
- [x] `plot_confusion(...)` → confusion matrix with counts and row %
- [ ] Results table: 3 prompt sets + trivial baselines (`clip_zeroshot_results.csv`)
- [ ] Confusion matrices (`figures/clip_confusion.png`)

### Phase 5: Analysis and report
- [ ] Which grades CLIP is biased towards (confusion matrix, prediction counts)
- [ ] Why zero-shot is hard here: few fundus photos in CLIP's training data, and the preprocessed images look unlike natural photos
- [ ] Prompt sensitivity and binary results
- [ ] Linear probe vs zero-shot: is the bottleneck the image features or the text prompts?
- [ ] Report sections: Method (preprocessing + prompts), Results (tables + CMs), Discussion (failure cases)

---

## _TBD_: 1. Classical baseline (handcrafted texture/colour features + SVM)

*Owner: fill in your name, plan and checklist.*

- [ ] Use `splits.csv`: train on `train`, tune on `val`, report on `test` only
- [ ] Input: preprocessed images from the `01_preprocess` output (same images as every other model)
- [ ] Features: … (e.g. colour histograms / statistics, GLCM or LBP texture, …)
- [ ] SVM training and tuning (kernel, C, gamma on `val`; class weights for the imbalance): …
- [ ] Evaluate on the test split with `src/metrics.py` (`evaluate`, `plot_confusion`)
- [ ] Analysis: …

---

## _TBD_: 2. Fine-tuned ResNet-50 (Deep Learning M1)

*Owner: fill in your name, plan and checklist.*

- [ ] Use `splits.csv`: train on `train`, early stopping / tuning on `val`, report on `test` only
- [ ] Input: preprocessed images from the `01_preprocess` output (`aptos_224/<id_code>.png`)
- [ ] Augmentation on the train split: `from src.augment import augment` (README section 3)
- [ ] Training setup: ImageNet weights, which layers to unfreeze, optimiser, learning rate, epochs, loss (class weights?): …
- [ ] Evaluate on the test split with `src/metrics.py`
- [ ] Analysis: …

---

## Liger: 3. CNN, a different architecture (Deep Learning M2)

Notebook: `notebooks/03_cnn.ipynb`

- [x] Architecture: CNN trained **from scratch** following Pratt et al. (2016): 10 conv layers, 3×3, in pairs (32, 32, 64, 64, 128, 128, 256, 256, 512, 512, as in Fig. 2 of the paper), BatchNorm, LeakyReLU, max-pooling after each pair, flatten → FC 256 → 5 grades; 11.1 M parameters. Why: a plain CNN without pre-training, the counterpart of the fine-tuned ResNet-50 (from scratch vs transfer learning). Differences from the paper (224×224 input, fewer poolings, smaller dense head, …) are listed in the notebook
- [x] Use `splits.csv`: train on `train`, early stopping / tuning on `val`, report on `test` only
- [x] Input: preprocessed images from the `01_preprocess` output (same images as every other model)
- [x] Augmentation on the train split: `src/augment.py`
- [x] Training setup: SGD + Nesterov momentum, lr 0.005 with a 3-epoch warm-up, ÷10 when val QWK stalls, weight decay 5e-4, dropout 0.5, class-weighted cross-entropy (square root of the inverse class frequency), batch 32, up to 40 epochs; the best epoch by val QWK is kept
- [x] Evaluate on the test split with `src/metrics.py`: **accuracy 0.738, macro-F1 0.525, QWK 0.820** (val QWK 0.838 at epoch 35); training 12.2 min, inference 2.0 ms/image (Kaggle GPU). A second run with the same settings gave QWK 0.801 (GPU non-determinism), so differences of ~0.02 between runs are noise
- [x] Per grade (test recall): No DR 97 %, Mild 36 %, Moderate 68 %, Severe 28 %, Proliferative 27 %; about half of the Severe and Proliferative images are predicted as Moderate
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
| 3 | He et al., 2016. *Deep Residual Learning for Image Recognition* (ResNet) | ResNet-50 | ResNet-50 owner | [ ] |
| 4 | Pratt et al., 2016. *Convolutional Neural Networks for Diabetic Retinopathy*, MIUA 2016 (Procedia Computer Science) | CNN | Liger | [ ] |
| 5 | A handcrafted features + SVM paper for DR grading (owner to choose) | Classical baseline | SVM owner | [ ] |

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
- [ ] **SVM baseline** (SVM owner): which texture/colour features, why they relate to DR lesions, how the SVM separates the classes
- [ ] **ResNet-50** (ResNet-50 owner): residual blocks, ImageNet pre-training, fine-tuning; why transfer learning on a small dataset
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
| Accuracy / macro-F1 / QWK | | | 0.738 / 0.525 / 0.820 | |
| Needs labelled data | | | Yes | No |
| Training time | | | 12 min (GPU) | None |
| Inference time | | | 2.0 ms/image (GPU) | |
| Interpretability | | | | |
| Model size (parameters) | | | 11.1 M | |
| Main failure cases | | | Severe / Proliferative → Moderate; Mild ↔ Moderate | |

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
