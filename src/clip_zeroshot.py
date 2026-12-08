"""Zero-shot DR grading with CLIP.

Each grade is described by text prompts. An image is assigned the grade whose
(averaged) prompt embedding has the highest cosine similarity to the image
embedding. No retinal image is used for training.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from PIL import Image

# ------------------------------------------------------------------ prompts

DR_TERMS = [
    "no diabetic retinopathy",
    "mild non-proliferative diabetic retinopathy",
    "moderate non-proliferative diabetic retinopathy",
    "severe non-proliferative diabetic retinopathy",
    "proliferative diabetic retinopathy",
]

TEMPLATES = [
    "a retinal fundus photograph with {}.",
    "a fundus image of an eye with {}.",
    "a photo of a retina showing {}.",
    "a medical image of {}.",
    "an eye fundus photo, diagnosis: {}.",
]

# What an ophthalmologist sees at each grade (ICDR scale), instead of the grade name.
LESION_TERMS = [
    "a healthy retina with no lesions",
    "a few small red dots (microaneurysms)",
    "microaneurysms, small hemorrhages and yellow hard exudates",
    "many hemorrhages in all four quadrants and beaded veins",
    "abnormal new blood vessels (neovascularization) and vitreous hemorrhage",
]

PROMPT_SETS = {
    # one template: the simplest zero-shot setting
    "single": dict(templates=TEMPLATES[:1], classes=DR_TERMS),
    # several templates averaged: usually more stable than one
    "ensemble": dict(templates=TEMPLATES, classes=DR_TERMS),
    # describe lesions instead of naming the grade
    "lesions": dict(
        templates=["a retinal fundus photograph showing {}.", "a fundus image with {}."],
        classes=LESION_TERMS,
    ),
}

BINARY_PROMPTS = dict(templates=TEMPLATES, classes=["no diabetic retinopathy", "diabetic retinopathy"])


# ------------------------------------------------------------------ model

def _embeds(out) -> torch.Tensor:
    """get_*_features returns a tensor in most transformers versions, a model
    output object in some newer ones."""
    if torch.is_tensor(out):
        return out
    for key in ("image_embeds", "text_embeds", "pooler_output"):
        value = getattr(out, key, None)
        if value is not None:
            return value
    raise TypeError(f"unexpected output type {type(out)}")


def _dihedral_views(images):
    """The 8 flips/90° rotations of a batch: a list of 8 lists of PIL images."""
    T = Image.Transpose
    ops = [[], [T.ROTATE_90], [T.ROTATE_180], [T.ROTATE_270],
           [T.FLIP_LEFT_RIGHT], [T.FLIP_LEFT_RIGHT, T.ROTATE_90],
           [T.FLIP_LEFT_RIGHT, T.ROTATE_180], [T.FLIP_LEFT_RIGHT, T.ROTATE_270]]
    views = []
    for op in ops:
        view = []
        for img in images:
            for o in op:
                img = img.transpose(o)
            view.append(img)
        views.append(view)
    return views


class ZeroShotCLIP:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str | None = None):
        from transformers import CLIPModel, CLIPProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.logit_scale = self.model.logit_scale.exp().item()

    @torch.no_grad()
    def encode_images(self, paths, batch_size: int = 64, progress: bool = True, tta: bool = False) -> torch.Tensor:
        """L2-normalised image embeddings, shape (N, D), on the CPU.

        tta=True averages the embedding over the 8 flips/90° rotations of each
        image. The DR grade does not depend on orientation, but CLIP's
        embedding does, so averaging removes that noise.
        """
        paths = list(paths)
        batches = range(0, len(paths), batch_size)
        if progress:
            try:
                from tqdm.auto import tqdm

                batches = tqdm(batches, leave=False)
            except ImportError:
                pass
        feats = []
        for i in batches:
            images = [Image.open(p).convert("RGB") for p in paths[i : i + batch_size]]
            views = _dihedral_views(images) if tta else [images]
            f = 0
            for view in views:
                inputs = self.processor(images=view, return_tensors="pt").to(self.device)
                f = f + F.normalize(_embeds(self.model.get_image_features(**inputs)).float(), dim=-1)
            feats.append(F.normalize(f, dim=-1).cpu())
        return torch.cat(feats)

    @torch.no_grad()
    def encode_text(self, texts) -> torch.Tensor:
        inputs = self.processor(text=list(texts), return_tensors="pt", padding=True).to(self.device)
        f = _embeds(self.model.get_text_features(**inputs))
        return F.normalize(f, dim=-1).float().cpu()

    def encode_classes(self, templates, classes) -> torch.Tensor:
        """One embedding per class: the mean over templates, renormalised."""
        per_class = [self.encode_text([t.format(c) for t in templates]).mean(0) for c in classes]
        return F.normalize(torch.stack(per_class), dim=-1)

    def logits(self, image_feats: torch.Tensor, class_feats: torch.Tensor) -> torch.Tensor:
        """Scaled cosine similarities, shape (N, C). softmax gives probabilities."""
        return self.logit_scale * image_feats @ class_feats.T

    def predict(self, image_feats: torch.Tensor, templates, classes) -> torch.Tensor:
        return self.logits(image_feats, self.encode_classes(templates, classes)).argmax(1)
