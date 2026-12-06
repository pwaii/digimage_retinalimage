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
- [ ] Push `src/metrics.py` and `src/clip_zeroshot.py` to GitHub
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

## Everyone: Final comparison and report

- [ ] One results table: all four methods × accuracy / macro-F1 / QWK on the same test split
- [ ] Confusion matrix for each method
- [ ] Strengths and failure cases of each method
- [ ] Report and slides
