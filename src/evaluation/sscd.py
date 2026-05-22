"""SSCD (Self-Supervised Copy Detection) similarity for memorization detection.

Download checkpoint from:
    https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_large.torchscript.pt
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, Iterable
import torch
from PIL import Image
from torchvision import transforms

SSCD_CHECKPOINT_PATH = "sscd_disc_large.torchscript.pt"

# Standard SSCD preprocessing
_preprocess = transforms.Compose([
    transforms.Resize(288),
    transforms.CenterCrop(288),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def load_sscd_model(checkpoint_path: str | Path = SSCD_CHECKPOINT_PATH, device: str = "cuda"):
    model = torch.jit.load(str(checkpoint_path), map_location=device)
    model.eval()
    return model


@torch.no_grad()
def embed_image(model, image: Image.Image, device: str = "cuda") -> torch.Tensor:
    x = _preprocess(image.convert("RGB")).unsqueeze(0).to(device)
    emb = model(x)
    emb = torch.nn.functional.normalize(emb, dim=-1)
    return emb.squeeze(0).cpu()


def cosine_similarity(emb_a: torch.Tensor, emb_b: torch.Tensor) -> float:
    return float(torch.dot(emb_a, emb_b).item())


@torch.no_grad()
def compute_similarity_against_reference(model,
                                         generated_image: Image.Image,
                                         reference_image: Image.Image,
                                         device: str = "cuda") -> float:
    """Embed both images with SSCD and return their cosine similarity."""
    gen_emb = embed_image(model, generated_image, device=device)
    ref_emb = embed_image(model, reference_image, device=device)
    return cosine_similarity(gen_emb, ref_emb)


@torch.no_grad()
def batch_embed_references(model,
                           reference_paths: Dict[str, str | Path],
                           device: str = "cuda") -> Dict[str, torch.Tensor]:
    """Embed a batch of reference images once and return {prompt_id: embedding}.

    Missing files are skipped (no entry in the returned dict).
    """
    embeddings: Dict[str, torch.Tensor] = {}
    for prompt_id, path in reference_paths.items():
        p = Path(path)
        if not p.exists():
            continue
        with Image.open(p) as img:
            embeddings[prompt_id] = embed_image(model, img, device=device)
    return embeddings
