# Diabetic Retinopathy Severity Grading from Retinal Images

We classify the severity of diabetic retinopathy (DR) from retinal fundus photos into five grades, using the public [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection) dataset.

| Grade | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Name | No DR | Mild | Moderate | Severe | Proliferative DR |

Photos come from many different cameras, so lighting and quality vary a lot. We handle this with image processing (black-border cropping, Gaussian-blur background subtraction, CLAHE), then compare four models. **Every model uses the same preprocessed images**, so the comparison is between models:

| # | Approach | Owner |
|---|---|---|
| 1 | Classical baseline: handcrafted texture/color features + SVM | Ice |
| 2 | Fine-tuned ResNet-50 (ImageNet pre-trained) | Kittichot |
| 3 | CNN with a different architecture: Pratt-style CNN trained from scratch | Liger |
| 4 | Zero-shot classification with CLIP | Pinn |
| – | Preprocessing, augmentation, data split, metrics (shared) | Pinn |

All methods use **the same preprocessed images** and share a held-out test split. Report accuracy, macro precision, macro recall, macro-F1, quadratic weighted kappa (QWK), and confusion matrices.

Progress and per-member checklists are in [PLAN.md](PLAN.md).

---

## Repository layout

```
splits.csv                     shared train/val/test split (use this, do not make your own)
src/
  data.py                      load the data and the split
  preprocess.py                preprocessing pipeline (run once, output shared)
  augment.py                   training augmentation: random flip + rotation
  metrics.py                   accuracy, macro precision/recall/F1, QWK, confusion matrix
  clip_zeroshot.py             zero-shot CLIP classifier
notebooks/
  00_make_splits.ipynb         creates splits.csv (already done)
  01_preprocess.ipynb          preprocesses all images (already done)
  02_clip_zeroshot.ipynb       CLIP experiments
  03_cnn.ipynb                 CNN trained from scratch (Pratt et al., 2016)
  04_resnet50.ipynb            fine-tuned ResNet-50 (ImageNet weights)
  05_classical_baseline.ipynb  handcrafted fundus features + SVM
PLAN.md                        plan and checklists
```

Images are **never committed** to git (`.gitignore` blocks `data/`). They stay on Kaggle.

---

## Getting the data

We run everything on **Kaggle Notebooks**: the data is already there and the GPU is free.

### One-time setup
1. Open the [competition page](https://www.kaggle.com/competitions/aptos2019-blindness-detection), click **Join Competition** and accept the rules. Without this you get a 403 error.
2. Verify your phone number in Kaggle **Settings**. Without it you cannot turn on Internet or GPU in a notebook.

### In each notebook
In the right-hand panel:
- **Add Input** → `aptos2019-blindness-detection`. It is mounted at `/kaggle/input/aptos2019-blindness-detection/`.
- **Add Input** → *Your Work* / *Notebooks* → `01_preprocess`, if you want the preprocessed images (see below). The notebook must be shared with you.
- **Internet → On**, needed to clone this repo and download pretrained weights.
- **Accelerator → GPU** for training or CLIP.

### What is in the dataset
- `train.csv` + `train_images/`: **3,662 labelled images**. We use only these.
- `test.csv` + `test_images/`: no public labels, so they are **not used**.
- The data is imbalanced: grade 0 is about 49 % of the images. This is why we report macro-F1 and QWK, not only accuracy.

### Running locally instead (optional)
`src/data.py` downloads the data with `kagglehub` when it is not on Kaggle (about 9–10 GB). It needs a Kaggle API token in `~/.kaggle/kaggle.json` and the competition rules accepted.

---

## Using the shared code in a Kaggle notebook

Put this in the first cell. It clones the repo and makes `src/` importable:

```python
import os, sys, subprocess
REPO_DIR = "/tmp/digimage_retinalimage"
if os.path.exists(REPO_DIR):
    subprocess.run(["git", "-C", REPO_DIR, "pull", "-q"], check=True)
else:
    subprocess.run(["git", "clone", "-q", "--depth", "1",
                    "https://github.com/pwaii/digimage_retinalimage.git", REPO_DIR], check=True)
sys.path.insert(0, REPO_DIR)
```

Kaggle uses the code that is on **GitHub**, not on your laptop: push your changes before running. The repo must be public, otherwise the clone fails.

### 1. The shared split (required)

```python
from src.data import load_splits, get_data_dir, GRADE_NAMES

splits = load_splits(data_dir=get_data_dir())   # id_code, diagnosis, split, path (original image)
train = splits[splits["split"] == "train"]      # 2,562 images, use for training
val   = splits[splits["split"] == "val"]        #   550 images, use for tuning / early stopping
test  = splits[splits["split"] == "test"]       #   550 images, use ONLY for the final numbers
```

The split is stratified (same class proportions in each part) with seed 42. **Do not tune anything on the test split.**

### 2. Preprocessed images

The `01_preprocess` notebook output holds every image (all 3,662) at 224×224 after our pipeline: crop black border → pad to square → resize 224 → Ben Graham → CLAHE → mask. **All models use these images.**

After adding the notebook output as input, the images are at:

```
/kaggle/input/<...>/aptos_224/<id_code>.png
```

The folders in between depend on the notebook slug and on Kaggle's layout; at the time of writing it is `/kaggle/input/notebooks/pinnakantak/01-preprocess/aptos_224`. Search recursively so any depth works (check with `!ls -R /kaggle/input | head`):

```python
import glob
PREP_DIR = glob.glob("/kaggle/input/**/aptos_224", recursive=True)[0]
splits["prep_path"] = [f"{PREP_DIR}/{i}.png" for i in splits["id_code"]]
```

To preprocess images yourself, for example at another size (keep the default settings, so the images match everyone else's):

```python
from src import preprocess as pp

img = pp.load_rgb(path)                  # RGB uint8
out = pp.preprocess(img, size=224)       # same as the images in aptos_224/
pp.preprocess_dataset(splits["path"], "/kaggle/working/aptos_384", size=384)   # all images
```

Pipeline details:
- **Crop**: keeps rows/columns where more than 1 % of pixels are brighter than 7. This ignores noisy pixels in the border.
- **Pad to square** before resizing, so eyes clipped at the top/bottom of the photo are not stretched.
- **Ben Graham**: `4·img − 4·GaussianBlur(img, σ) + 128`, with `σ = size / 60` (Ben Graham's original ratio, about 3.7 at 224). This removes uneven lighting and highlights vessels and lesions. A larger σ keeps more colour.
- **CLAHE** on the L channel of LAB (clip 2.0, 8×8 tiles), so colours are not shifted.
- **Mask**: everything outside the fundus is set to black.
### 3. Data augmentation (for the models you train)

Augmentation is **separate from preprocessing** and lives in `src/augment.py`. `augment(img)` applies a random horizontal/vertical flip and a random rotation (±180°). The DR grade does not depend on the orientation of the eye, so the label stays the same.

Rules:
- Apply it **on the fly while training**, with a new random draw every epoch. It is not saved to disk.
- Apply it to the **train split only**, never to val or test.
- Apply it to preprocessed images (the eye is already a centred disc, so rotation does not cut it off).

PyTorch example:

```python
import torch
from torch.utils.data import Dataset
from src.preprocess import load_rgb
from src.augment import augment

class FundusDataset(Dataset):
    def __init__(self, df, train):
        self.paths, self.labels, self.train = list(df["prep_path"]), list(df["diagnosis"]), train
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        img = load_rgb(self.paths[i])
        if self.train:
            img = augment(img)
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255   # then normalise as your model expects
        return x, self.labels[i]
```

In Keras, call `augment` inside a `tf.keras.utils.Sequence` or a generator in the same way. The built-in `RandomFlip("horizontal_and_vertical")` + `RandomRotation(0.5)` layers do the same thing.

### 4. Evaluation (use this so all numbers are comparable)

```python
from src.metrics import evaluate, plot_confusion

evaluate(y_true, y_pred)        # accuracy, macro_precision, macro_recall, macro_f1, qwk
plot_confusion(y_true, y_pred, title="ResNet-50")
```

Labels are the integers 0–4. Precision, recall and F1 are macro averages (every grade counts equally). QWK penalises errors by distance (predicting 4 for a 0 costs more than predicting 1).

---

## Classical baseline

The [classical notebook](notebooks/05_classical_baseline.ipynb) extracts Lab chroma histograms, green-channel local binary patterns (LBP), histogram of oriented gradients (HOG), and local bright/dark contrast from the preprocessed 224×224 images without augmentation. It fits feature scaling and SVMs on 2,562 training images and selects the model by QWK on the 550-image validation split, using macro-F1 to break ties.

The selected model is an RBF SVM with `C=10` and `gamma="scale"` using Lab, LBP, and local contrast.

| Split | Accuracy | Macro precision | Macro recall | Macro-F1 | QWK |
|---|---:|---:|---:|---:|---:|
| Validation (550 images) | 0.7582 | 0.5842 | 0.5275 | 0.5436 | 0.7822 |

Adding local contrast to Lab + LBP raised the linear SVM's validation QWK from 0.7220 to 0.7812. The saved notebook contains the validation run. Run its final evaluation cell to obtain the held-out test scores and confusion matrix.

## Status

- Split: done (`splits.csv`)
- Preprocessing: done, output shared on Kaggle (`01_preprocess` notebook)
- Zero-shot CLIP: done (`CLIP-result/`). Test zero-shot QWK 0.556 (ViT-B/32) → 0.630 (ViT-L/14, calibrated); linear probe on frozen ViT-L/14 features: accuracy 0.773 · macro-F1 0.597 · QWK 0.866
- CNN (Pratt-style, from scratch): done, test accuracy 0.743 · precision 0.594 · recall 0.521 · macro-F1 0.533 · QWK 0.818 (mean of 3 runs, notebook 03)
- Classical SVM: validation complete and test evaluation pending (notebook 05)
- ResNet-50: see [PLAN.md](PLAN.md)
