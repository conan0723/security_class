"""CLIP score for prompt-image alignment (utility metric)."""
from __future__ import annotations
import torch
import open_clip
from PIL import Image


def load_clip(device: str = "cuda"):
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-G-14", pretrained="laion2b_s12b_b42k"
    )
    tokenizer = open_clip.get_tokenizer("ViT-G-14")
    model = model.to(device).eval()
    return model, preprocess, tokenizer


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
