"""CLIP score for prompt-image alignment (utility metric)."""
from __future__ import annotations
from typing import Optional, Tuple
import torch
import open_clip
from PIL import Image

_CLIP_MODEL_NAME = "ViT-G-14"
_CLIP_PRETRAINED = "laion2b_s12b_b42k"

# Lazy-loaded singleton: (model, preprocess, tokenizer, device)
_clip_state: Optional[Tuple] = None


def load_clip(device: str = "cuda"):
    """Load CLIP fresh. Prefer `get_clip()` if you want caching."""
    model, _, preprocess = open_clip.create_model_and_transforms(
        _CLIP_MODEL_NAME, pretrained=_CLIP_PRETRAINED
    )
    tokenizer = open_clip.get_tokenizer(_CLIP_MODEL_NAME)
    model = model.to(device).eval()
    return model, preprocess, tokenizer


def get_clip(device: str = "cuda"):
    """Return cached CLIP (model, preprocess, tokenizer). Loads on first call."""
    global _clip_state
    if _clip_state is None or _clip_state[3] != device:
        model, preprocess, tokenizer = load_clip(device=device)
        _clip_state = (model, preprocess, tokenizer, device)
    return _clip_state[0], _clip_state[1], _clip_state[2]


@torch.no_grad()
def clip_score(model, preprocess, tokenizer, image: Image.Image, prompt: str,
               device: str = "cuda") -> float:
    img = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
    txt = tokenizer([prompt]).to(device)
    img_feat = model.encode_image(img)
    txt_feat = model.encode_text(txt)
    img_feat = torch.nn.functional.normalize(img_feat, dim=-1)
    txt_feat = torch.nn.functional.normalize(txt_feat, dim=-1)
    return float((img_feat * txt_feat).sum(dim=-1).item())


def compute_clip_score(image: Image.Image, prompt: str, device: str = "cuda") -> float:
    """Convenience wrapper using the cached CLIP model."""
    model, preprocess, tokenizer = get_clip(device=device)
    return clip_score(model, preprocess, tokenizer, image, prompt, device=device)
