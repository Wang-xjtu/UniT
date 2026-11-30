"""SALAD image retrieval for VGGT-Long-style loop detection.

Adapted from VGGT-Long by Kai Deng and contributors and SALAD by Sergio
Izquierdo and Javier Civera. Upstream notices are in THIRD_PARTY_NOTICES.md.
The SALAD portions are licensed under GPL-3.0; see licenses/SALAD-GPL-3.0.txt.
The optimal-transport functions below retain their OpenGlue MIT attribution.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from unit.inference.api import resolve_device
from unit.layers.vision_transformer import DinoVisionTransformer


# Adapted from OpenGlue, MIT license.
# https://github.com/ucuapps/OpenGlue/blob/main/models/superglue/optimal_transport.py
def _log_transport(
    log_source: torch.Tensor,
    log_target: torch.Tensor,
    scores: torch.Tensor,
) -> torch.Tensor:
    """Run the three Sinkhorn iterations used by the released SALAD model."""
    source_potential = torch.zeros_like(log_source)
    target_potential = torch.zeros_like(log_target)
    for _ in range(3):
        source_potential = log_source - torch.logsumexp(
            scores + target_potential.unsqueeze(1), dim=2,
        ).squeeze()
        target_potential = log_target - torch.logsumexp(
            scores + source_potential.unsqueeze(2), dim=1,
        ).squeeze()
    return scores + source_potential.unsqueeze(2) + target_potential.unsqueeze(1)


# Adapted from OpenGlue, MIT license.
# https://github.com/ucuapps/OpenGlue/blob/main/models/superglue/superglue.py
def _matching_probabilities(scores: torch.Tensor, dustbin: torch.Tensor) -> torch.Tensor:
    batch_size, clusters, patches = scores.shape
    augmented = torch.empty(
        batch_size, clusters + 1, patches, dtype=scores.dtype, device=scores.device,
    )
    augmented[:, :clusters] = scores
    augmented[:, clusters] = dustbin
    normalization = -torch.tensor(math.log(patches + clusters), device=scores.device)
    log_source = normalization.expand(clusters + 1).contiguous()
    log_source[-1] += math.log(patches - clusters)
    log_target = normalization.expand(patches).contiguous()
    probabilities = _log_transport(
        log_source.expand(batch_size, -1),
        log_target.expand(batch_size, -1),
        augmented,
    )
    return probabilities - normalization


class _SALAD(nn.Module):
    """Aggregate DINO patch features into a normalized retrieval descriptor."""

    def __init__(self) -> None:
        super().__init__()
        # These registered names and layer positions match dino_salad.ckpt.
        self.token_features = nn.Sequential(
            nn.Linear(768, 512), nn.ReLU(), nn.Linear(512, 256),
        )
        self.cluster_features = nn.Sequential(
            nn.Conv2d(768, 512, 1), nn.Dropout(0.3), nn.ReLU(), nn.Conv2d(512, 128, 1),
        )
        self.score = nn.Sequential(
            nn.Conv2d(768, 512, 1), nn.Dropout(0.3), nn.ReLU(), nn.Conv2d(512, 64, 1),
        )
        self.dust_bin = nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        features, token = inputs
        patches = self.cluster_features(features).flatten(2)
        scores = self.score(features).flatten(2)
        token = self.token_features(token)
        probabilities = _matching_probabilities(scores, self.dust_bin).exp()[:, :-1]
        # Broadcast the same weighted sum without allocating two repeated maps.
        aggregated = (patches.unsqueeze(2) * probabilities.unsqueeze(1)).sum(dim=-1)
        descriptor = torch.cat(
            (F.normalize(token, p=2, dim=-1), F.normalize(aggregated, p=2, dim=1).flatten(1)),
            dim=-1,
        )
        return F.normalize(descriptor, p=2, dim=-1)


class _RetrievalBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = DinoVisionTransformer(
            img_size=518,
            patch_size=14,
            embed_dim=768,
            depth=12,
            num_heads=12,
            init_values=1.0,
            num_register_tokens=0,
            interpolate_antialias=False,
            interpolate_offset=0.1,
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.model.prepare_tokens_with_masks(images)
        for block in self.model.blocks:
            tokens = block(tokens)
        tokens = self.model.norm(tokens)
        height, width = images.shape[-2:]
        features = tokens[:, 1:].reshape(-1, height // 14, width // 14, 768)
        return features.permute(0, 3, 1, 2), tokens[:, 0]


class _RetrievalModel(nn.Module):
    """Inference counterpart of VGGT-Long's VPRModel, with matching weight keys."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = _RetrievalBackbone()
        self.aggregator = _SALAD()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.aggregator(self.backbone(images))


def _load_model(
    salad_checkpoint: Path, dino_checkpoint: Path, device: torch.device,
) -> _RetrievalModel:
    model = _RetrievalModel()
    state = torch.load(dino_checkpoint, map_location="cpu", weights_only=True)
    model.backbone.model.load_state_dict(state, strict=True)
    del state
    state = torch.load(salad_checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    return model.to(device).eval()


def _read_retrieval_image(path: str | Path) -> torch.Tensor:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    try:
        resized = rgb.resize((336, 336), Image.Resampling.BILINEAR)
        try:
            pixels = np.array(resized, copy=True)
        finally:
            resized.close()
    finally:
        rgb.close()
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).float().div(255)
    mean = tensor.new_tensor((0.485, 0.456, 0.406))[:, None, None]
    std = tensor.new_tensor((0.229, 0.224, 0.225))[:, None, None]
    return (tensor - mean) / std


def _non_maximum_suppression(
    candidates: list[tuple[int, int, float]], threshold: int,
) -> list[tuple[int, int, float]]:
    """Suppress nearby frame pairs with the same rule as VGGT-Long."""
    if not candidates or threshold == 0:
        return candidates
    suppressed: set[int] = set()
    selected = []
    max_frame = max(second for _, second, _ in candidates)
    for first, second, score in candidates:
        if first in suppressed or second in suppressed:
            continue
        selected.append((first, second, score))
        suppressed.update(range(max(0, first - threshold), min(first + threshold + 1, second)))
        suppressed.update(range(max(first + 1, second - threshold), min(second + threshold + 1, max_frame + 1)))
    return selected


def _find_loop_candidates(
    descriptors: np.ndarray,
    *,
    similarity_threshold: float,
    top_k: int,
    nms_threshold: int,
) -> list[tuple[int, int, float]]:
    import faiss

    descriptors = np.ascontiguousarray(descriptors, dtype=np.float32)
    if descriptors.ndim != 2 or not np.isfinite(descriptors).all():
        raise ValueError("Retrieval descriptors must be a finite [frames, features] array")
    norms = np.linalg.norm(descriptors, axis=1)
    if np.any(norms <= 0) or not np.allclose(norms, 1, atol=1e-3):
        raise ValueError("Retrieval descriptors must have unit length")
    index = faiss.IndexFlatIP(descriptors.shape[1])
    index.add(descriptors)
    similarities, neighbors = index.search(descriptors, min(top_k + 1, len(descriptors)))
    scores: dict[tuple[int, int], float] = {}
    for frame, (neighbor_row, similarity_row) in enumerate(zip(neighbors, similarities)):
        # With identical descriptors, tied results may omit the query itself.
        matches = [
            (neighbor, similarity)
            for neighbor, similarity in zip(neighbor_row, similarity_row)
            if neighbor >= 0 and neighbor != frame
        ][:top_k]
        for neighbor, similarity in matches:
            neighbor = int(neighbor)
            if abs(frame - neighbor) <= 10 or similarity <= similarity_threshold:
                continue
            pair = (min(frame, neighbor), max(frame, neighbor))
            scores[pair] = max(scores.get(pair, -1.0), float(similarity))
    candidates = [(first, second, score) for (first, second), score in scores.items()]
    candidates.sort(key=lambda pair: (-pair[2], pair[0], pair[1]))
    candidates = _non_maximum_suppression(candidates, nms_threshold)
    # Descending frame indices match the loop-window ordering in VGGT-Long.
    return [(second, first, score) for first, second, score in candidates]


def detect_loops(
    paths: Sequence[str | Path],
    *,
    salad_checkpoint: str | Path,
    dino_checkpoint: str | Path,
    device: str | torch.device = "auto",
    batch_size: int = 8,
    similarity_threshold: float = 0.85,
    top_k: int = 5,
    nms_threshold: int = 25,
) -> list[tuple[int, int, float]]:
    """Find revisited frames in exactly the supplied image order.

    Each result is ``(later_frame, earlier_frame, cosine_similarity)``. Frame
    indices refer to this selected sequence, after any caller-applied stride.
    The retrieval model is released before the function returns.
    """
    if not paths:
        raise ValueError("Loop detection requires at least one image")
    for name, value in (("batch_size", batch_size), ("top_k", top_k)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(nms_threshold, bool) or not isinstance(nms_threshold, int) or nms_threshold < 0:
        raise ValueError("nms_threshold must be a non-negative integer")
    if not np.isfinite(similarity_threshold) or not -1 <= similarity_threshold <= 1:
        raise ValueError("similarity_threshold must be finite and between -1 and 1")
    checkpoints = [Path(path).expanduser() for path in (salad_checkpoint, dino_checkpoint)]
    for path in [*checkpoints, *(Path(path).expanduser() for path in paths)]:
        if not path.is_file():
            raise FileNotFoundError(f"Loop detection file not found: {path}")
    try:
        import faiss  # noqa: F401
    except ImportError as error:
        raise ImportError("Loop detection requires: pip install -e '.[long]'") from error

    selected_device = resolve_device(device)
    model = _load_model(checkpoints[0], checkpoints[1], selected_device)
    descriptors = []
    try:
        with torch.inference_mode():
            for start in range(0, len(paths), batch_size):
                batch = torch.stack([
                    _read_retrieval_image(Path(path).expanduser())
                    for path in paths[start:start + batch_size]
                ]).to(selected_device)
                with torch.autocast(
                    device_type=selected_device.type,
                    dtype=torch.float16,
                    enabled=selected_device.type == "cuda",
                ):
                    features = model(batch)
                descriptors.append(features.float().cpu())
                del batch, features
    finally:
        del model
        if selected_device.type == "cuda":
            with torch.cuda.device(selected_device):
                torch.cuda.empty_cache()
    return _find_loop_candidates(
        torch.cat(descriptors).numpy(),
        similarity_threshold=similarity_threshold,
        top_k=top_k,
        nms_threshold=nms_threshold,
    )
