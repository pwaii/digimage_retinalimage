"""Preprocessing for retinal fundus images.

One pipeline, used for every model (SVM, ResNet-50, CNN, CLIP):
  1. crop_black_border  remove the black frame around the eye
  2. pad_to_square      keep the aspect ratio when the eye is clipped top/bottom
  3. resize             to size x size
  4. ben_graham         Gaussian-blur background subtraction (uneven lighting)
  5. apply_clahe        local contrast enhancement on the L channel of LAB
  6. circle_mask +      black out everything outside the fundus, including the
     fundus_mask        straight edges of eyes clipped at the top/bottom

Training-time augmentation (flip + rotation) is separate: see src/augment.py.

All images are RGB uint8 numpy arrays.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


# ---------------------------------------------------------------- I/O

def load_rgb(path: str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_rgb(path: str, img: np.ndarray) -> None:
    if not cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)):
        raise IOError(f"could not write {path}")


# ---------------------------------------------------------------- steps

def crop_black_border(img: np.ndarray, tol: int = 7, min_frac: float = 0.01) -> np.ndarray:
    """Crop to the rows/columns where more than `min_frac` of pixels are brighter
    than `tol`. The fraction ignores stray noisy pixels in the black border."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    rows = np.flatnonzero(mask.mean(axis=1) > min_frac)
    cols = np.flatnonzero(mask.mean(axis=0) > min_frac)
    if rows.size == 0 or cols.size == 0:  # image is (almost) all black
        return img
    return img[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def pad_to_square(img: np.ndarray) -> np.ndarray:
    """Pad with black to a centred square, so resizing does not distort the eye."""
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(
        img, top, s - h - top, left, s - w - left, cv2.BORDER_CONSTANT, value=0
    )


def resize(img: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def ben_graham(img: np.ndarray, sigma: float | None = None) -> np.ndarray:
    """4*img - 4*GaussianBlur(img) + 128.

    Subtracting the blurred image removes the slowly varying illumination and
    keeps local detail (vessels, microaneurysms, exudates). Default sigma keeps
    Ben Graham's original ratio: radius 300 px -> sigma 10, i.e. sigma = size / 60.
    """
    if sigma is None:
        sigma = img.shape[0] / 60
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 4, blur, -4, 128)


def apply_clahe(img: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    """CLAHE on the lightness channel only, so colours are not shifted."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def circle_mask(img: np.ndarray, scale: float = 0.95) -> np.ndarray:
    """Black out pixels outside a centred circle of radius scale * size / 2.
    scale < 1 also hides the bright ring Ben Graham leaves at the fundus edge."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (w // 2, h // 2), int(scale * min(h, w) / 2), 1, -1)
    return img * mask[..., None]


def fundus_mask(img: np.ndarray, tol: int = 7, erode: float = 0.025) -> np.ndarray:
    """1 where the eye is, 0 on the black background, shrunk by erode * size.

    Needed when the eye is clipped at the top/bottom of the photo: the circle
    mask does not cover those straight edges, and Ben Graham leaves a bright
    band there. Compute it *before* the photometric steps."""
    mask = (cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > tol).astype(np.uint8)
    # Fill holes (very dark patches inside the eye) so erosion cannot grow them.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, 1, thickness=cv2.FILLED)
    k = max(1, int(erode * min(img.shape[:2])))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    return cv2.erode(mask, kernel)


# ---------------------------------------------------------------- pipeline

def prepare(img: np.ndarray, size: int = 224, tol: int = 7) -> np.ndarray:
    """Steps 1-3 (geometry): crop black border, pad to square, resize."""
    return resize(pad_to_square(crop_black_border(img, tol)), size)


def apply_mask(img: np.ndarray, mask: np.ndarray, circle_scale: float = 0.95) -> np.ndarray:
    """Step 6: black out everything outside the fundus (circle mask combined with
    the eroded fundus mask computed on the prepared image)."""
    return circle_mask(img, circle_scale) * mask[..., None]


def preprocess(
    img: np.ndarray,
    size: int = 224,
    ben_sigma: float | None = None,
    clahe_clip: float = 2.0,
    clahe_grid: int = 8,
    circle_scale: float = 0.95,
    tol: int = 7,
) -> np.ndarray:
    """The project's pipeline. Keep the defaults so everyone gets the same images."""
    img = prepare(img, size, tol)
    mask = fundus_mask(img, tol)
    img = ben_graham(img, ben_sigma)
    img = apply_clahe(img, clahe_clip, clahe_grid)
    return apply_mask(img, mask, circle_scale)


def preprocess_steps(img: np.ndarray, size: int = 224) -> dict[str, np.ndarray]:
    """The image after each step of the pipeline, for the before/after figure.
    The last entry equals `preprocess(img, size)`."""
    base = prepare(img, size)
    mask = fundus_mask(base)
    ben = ben_graham(base)
    return {
        "original": img,
        "crop": apply_mask(base, mask),
        "ben_graham": apply_mask(ben, mask),
        "clahe": apply_mask(apply_clahe(ben), mask),
    }


def preprocess_dataset(
    src_paths,
    out_dir: str,
    size: int = 224,
    n_workers: int | None = None,
    overwrite: bool = False,
) -> None:
    """Write out_dir/<image id>.png with `preprocess` for every image.

    Existing files are skipped unless overwrite=True, so an interrupted run can
    be resumed.
    """
    src_paths = list(src_paths)
    os.makedirs(out_dir, exist_ok=True)

    def one(src: str) -> None:
        stem = os.path.splitext(os.path.basename(src))[0]
        dst = os.path.join(out_dir, f"{stem}.png")
        if overwrite or not os.path.exists(dst):
            save_rgb(dst, preprocess(load_rgb(src), size))

    # OpenCV releases the GIL, so threads give real parallelism here.
    with ThreadPoolExecutor(n_workers or os.cpu_count()) as ex:
        results = ex.map(one, src_paths)
        try:
            from tqdm.auto import tqdm

            results = tqdm(results, total=len(src_paths))
        except ImportError:
            pass
        for _ in results:  # also re-raises any worker exception
            pass
