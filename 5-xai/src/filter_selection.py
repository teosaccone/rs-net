"""Selezione ragionata di filtri attivi/diversi (data-free e opzionalmente su immagini Cityscapes)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

import xai_conf
from activation_maximization import FeatureHook


def _find_associated_conv(model: nn.Module, layer_name: str) -> nn.Conv2d | None:
    """Trova il layer Conv2d corrispondente (anche quando layer_name punta a ReLU o Dropout2d)."""
    modules = dict(model.named_modules())
    mod = modules.get(layer_name)
    if isinstance(mod, nn.Conv2d):
        return mod

    if layer_name.startswith("backbone.features."):
        idx = int(layer_name.split(".")[-1])
        for prev_idx in range(idx - 1, -1, -1):
            cand = modules.get(f"backbone.features.{prev_idx}")
            if isinstance(cand, nn.Conv2d):
                return cand

    if layer_name == "head.drop6":
        return modules.get("head.fc6")  # type: ignore[return-value]
    if layer_name == "head.drop7":
        return modules.get("head.fc7")  # type: ignore[return-value]
    return None


def _greedy_diverse_indices(
    vectors: torch.Tensor,
    scores: torch.Tensor,
    n_select: int,
    valid_mask: torch.Tensor | None = None,
) -> list[int]:
    """Selezione greedy MMR: massimizza score evitando filtri quasi collineari (bassa diversità coseno)."""
    n_total = vectors.size(0)
    n_select = min(n_select, n_total)
    norms = vectors.norm(dim=1, keepdim=True).clamp(min=1e-8)
    unit = vectors / norms

    if valid_mask is None or int(valid_mask.sum().item()) < n_select:
        valid_mask = torch.ones(n_total, dtype=torch.bool)

    valid_scores = scores[valid_mask]
    s_min, s_max = valid_scores.min(), valid_scores.max()
    norm_scores = ((scores - s_min) / (s_max - s_min + 1e-8)).clamp(0.0, 1.0)
    norm_scores = torch.where(valid_mask, norm_scores, torch.full_like(norm_scores, -float("inf")))

    selected: list[int] = [int(torch.argmax(norm_scores).item())]
    max_sims = torch.zeros(n_total, dtype=vectors.dtype)

    while len(selected) < n_select:
        last_sim = torch.abs(unit @ unit[selected[-1]])
        max_sims = torch.maximum(max_sims, last_sim)
        mmr = 0.65 * norm_scores - 0.35 * max_sims
        for idx in selected:
            mmr[idx] = -float("inf")
        best_idx = int(torch.argmax(mmr).item())
        if best_idx in selected:
            break
        selected.append(best_idx)

    return selected


@torch.no_grad()
def select_filters_data_free(
    model: nn.Module,
    layer_name: str,
    n_filters: int = 4,
    input_size: tuple[int, int] = xai_conf.TARGET_INPUT_SIZE,
    seed: int = xai_conf.SEED,
) -> list[int]:
    """Seleziona `n_filters` canali non morti e diversificati senza richiedere il dataset su disco.

    Combina energia dei pesi Conv2d, risposta su probe sintetici multi-frequenza (per filtrare canali
    ReLU morti) e selezione greedy per diversità coseno.
    """
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    h, w = input_size

    # Probe sintetici multi-scala: rumore liscio + pattern sinusoidali orientati + rumore bianco attenuato
    probes = []
    for k in range(4):
        low = torch.randn(1, 3, h // 8, w // 8, generator=gen)
        up = F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False)
        probes.append(up * 1.2)
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij"
    )
    for freq, ang in [(6.0, 0.0), (10.0, math.pi / 4), (10.0, math.pi / 2), (16.0, -math.pi / 4)]:
        wave = torch.sin(freq * math.pi * (xx * math.cos(ang) + yy * math.sin(ang)))
        probes.append(wave[None, None].repeat(1, 3, 1, 1))
    probe_batch = torch.cat(probes, dim=0).to(device)

    with FeatureHook(model, layer_name) as hook:
        _ = model(probe_batch)
        act = hook.activation
        if act is None:
            raise RuntimeError(f"Impossibile leggere attivazioni per '{layer_name}'")

    # Energia spaziale per canale [C] e profilo di risposta sui probe [C, B]
    ch_energy = act.abs().mean(dim=(2, 3))  # [B, C]
    mean_energy = ch_energy.mean(dim=0)     # [C]
    probe_profile = ch_energy.t()           # [C, B]

    conv = _find_associated_conv(model, layer_name)
    if conv is not None:
        weights_flat = conv.weight.detach().reshape(conv.out_channels, -1)
        w_norms = weights_flat.norm(dim=1)
        score = (mean_energy / (mean_energy.max() + 1e-8)) + 0.5 * (w_norms / (w_norms.max() + 1e-8))
        vectors = weights_flat
    else:
        score = mean_energy
        vectors = probe_profile

    # Esclude eventuali canali morti sui probe (mantenendo la scala dei canali attivi intatta)
    alive_mask = mean_energy > 1e-7
    return _greedy_diverse_indices(vectors.cpu(), score.cpu(), n_filters, valid_mask=alive_mask.cpu())


@torch.no_grad()
def find_top_activating_patches(
    model: nn.Module,
    data_root: Path,
    layer_name: str,
    channels: list[int],
    max_images: int = 32,
    eval_size: tuple[int, int] = (256, 512),
    patch_size: int = 128,
) -> dict[int, dict[str, Any]]:
    """Opzionale (se DATA_ROOT esiste): trova le patch reali di Cityscapes val più attivanti per canale."""
    img_paths = sorted((data_root / "leftImg8bit" / "val").rglob("*_leftImg8bit.png"))[:max_images]
    if not img_paths:
        return {}

    device = next(model.parameters()).device
    mean = np.array(xai_conf.IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(xai_conf.IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)

    best: dict[int, dict[str, Any]] = {
        ch: {"max_val": -float("inf"), "patch_np": None, "image_name": ""} for ch in channels
    }
    eh, ew = eval_size
    half = patch_size // 2

    with FeatureHook(model, layer_name) as hook:
        for path in img_paths:
            pil = Image.open(path).convert("RGB").resize((ew, eh), Image.Resampling.BILINEAR)
            img_01 = np.asarray(pil, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(((img_01 - mean) / std).transpose(2, 0, 1))[None].to(device)
            _ = model(tensor)
            act = hook.activation
            if act is None:
                continue
            _, _, ah, aw = act.shape
            for ch in channels:
                fmap = act[0, ch]
                flat_idx = int(torch.argmax(fmap).item())
                val = float(fmap.view(-1)[flat_idx].item())
                if val > best[ch]["max_val"]:
                    ay, ax = divmod(flat_idx, aw)
                    cy = int((ay + 0.5) / ah * eh)
                    cx = int((ax + 0.5) / aw * ew)
                    top = max(0, min(eh - patch_size, cy - half))
                    left = max(0, min(ew - patch_size, cx - half))
                    best[ch] = {
                        "max_val": val,
                        "patch_np": img_01[top : top + patch_size, left : left + patch_size].copy(),
                        "image_name": path.name,
                    }
    return best
