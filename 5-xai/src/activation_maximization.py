"""Motore ActivationMaximization in PyTorch puro per reti FCN di segmentazione semantica."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import xai_conf


class FeatureHook:
    """Context manager per catturare l'attivazione intermedia di un modulo tramite forward hook."""

    def __init__(self, model: nn.Module, layer_name: str):
        modules = dict(model.named_modules())
        if layer_name not in modules:
            available = [n for n, m in model.named_modules() if len(list(m.children())) == 0]
            raise KeyError(f"Layer '{layer_name}' non trovato. Esempi disponibili: {available[:12]}")
        self.module = modules[layer_name]
        self.activation: torch.Tensor | None = None
        self._handle = None

    def _hook_fn(self, _module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
        self.activation = output

    def __enter__(self) -> FeatureHook:
        self._handle = self.module.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, *_args) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


@dataclass
class ActivationMaximizationConfig:
    """Iperparametri di ottimizzazione, pre-condizionamento e regolarizzazione."""

    input_size: tuple[int, int] = xai_conf.TARGET_INPUT_SIZE
    steps: int = 300
    lr: float = 0.05
    param_mode: Literal["fourier", "pixel"] = "fourier"
    fft_decay_power: float = 1.2
    color_decorrelate: bool = True
    chroma_scale: float = 0.28
    logit_l2_weight: float = 0.025
    init_std: float = 0.05
    objective_mode: Literal["mean", "center", "contrast"] = "mean"
    contrast_weight: float = 0.5
    border_frac: float = 0.10
    tv_weight: float = 1.5
    l2_weight: float = 0.2
    jitter_px: int = 6
    scale_range: tuple[float, float] = (0.95, 1.05)
    rotate_deg: float = 3.0
    seed: int = xai_conf.SEED


@dataclass
class AMResult:
    """Risultato di una singola ottimizzazione Activation Maximization."""

    image_np: np.ndarray              # [H, W, 3] float32 in [0, 1]
    image_tensor: torch.Tensor        # [1, 3, H, W] normalizzato ImageNet (su CPU)
    history: dict[str, list[float]] = field(default_factory=dict)
    initial_activation: float = 0.0
    final_activation: float = 0.0
    layer_name: str = "output"
    target_idx: int = 0
    activation_shape: tuple[int, ...] = ()


class _FourierImageParam(nn.Module):
    """Parameterizzazione nello spazio di Fourier 2D con decadimento 1/f^p e decorrelazione colore opponent."""

    def __init__(
        self,
        height: int,
        width: int,
        decay_power: float,
        init_std: float,
        color_decorrelate: bool,
        chroma_scale: float,
        device: torch.device,
    ):
        super().__init__()
        self.height = height
        self.width = width
        self.color_decorrelate = color_decorrelate

        fy = torch.fft.fftfreq(height, d=1.0, device=device)[:, None]
        fx = torch.fft.rfftfreq(width, d=1.0, device=device)[None, :]
        freqs = torch.sqrt(fy ** 2 + fx ** 2)
        cutoff = 1.0 / max(height, width)
        scale = 1.0 / torch.clamp(freqs, min=cutoff) ** decay_power
        scale = scale / torch.sqrt(torch.mean(scale ** 2))
        self.register_buffer("scale", scale[None, None, :, :])  # [1, 1, H, W//2+1]

        # Base ortonormale opponent-color (luminanza, rosso-verde, giallo-blu):
        # riduce le tinte "neon" sbilanciando l'energia verso la luminanza naturale.
        s1 = 1.0 / math.sqrt(3.0)
        s2 = 1.0 / math.sqrt(2.0)
        s3 = 1.0 / math.sqrt(6.0)
        color_mat = torch.tensor(
            [
                [s1, s1, s1],
                [s2 * chroma_scale, -s2 * chroma_scale, 0.0],
                [s3 * chroma_scale, s3 * chroma_scale, -2.0 * s3 * chroma_scale],
            ],
            dtype=torch.float32,
            device=device,
        )
        self.register_buffer("color_mat", color_mat)

        spec_init = torch.randn(1, 3, height, width // 2 + 1, 2, device=device) * init_std
        self.spectrum = nn.Parameter(spec_init)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        complex_spec = torch.view_as_complex(self.spectrum) * self.scale
        spatial = torch.fft.irfft2(complex_spec, s=(self.height, self.width), norm="ortho")
        rgb_logits = torch.einsum("bchw,cd->bdhw", spatial, self.color_mat) if self.color_decorrelate else spatial
        return torch.sigmoid(rgb_logits), rgb_logits


class _PixelImageParam(nn.Module):
    """Parameterizzazione diretta nello spazio pixel tramite sigmoid (baseline / ablation)."""

    def __init__(self, height: int, width: int, init_std: float, device: torch.device):
        super().__init__()
        self.logits = nn.Parameter(torch.randn(1, 3, height, width, device=device) * init_std)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.sigmoid(self.logits), self.logits


def total_variation_loss(img_01: torch.Tensor) -> torch.Tensor:
    """Total Variation L1 normalizzata su [1, 3, H, W]: attenua rumore e artefatti a scacchiera."""
    diff_h = (img_01[:, :, 1:, :] - img_01[:, :, :-1, :]).abs().mean()
    diff_w = (img_01[:, :, :, 1:] - img_01[:, :, :, :-1]).abs().mean()
    return 0.5 * (diff_h + diff_w)


def apply_transformation_robustness(
    x: torch.Tensor,
    jitter_px: int,
    scale_range: tuple[float, float],
    rotate_deg: float,
) -> torch.Tensor:
    """Applica traslazione reflection-padded, micro-scaling e micro-rotazione differenziabili."""
    _, _, h, w = x.shape
    out = x

    if jitter_px > 0:
        pad = jitter_px
        padded = F.pad(out, (pad, pad, pad, pad), mode="reflect")
        dy = int(torch.randint(-pad, pad + 1, (1,), device=out.device).item())
        dx = int(torch.randint(-pad, pad + 1, (1,), device=out.device).item())
        out = padded[:, :, pad + dy : pad + dy + h, pad + dx : pad + dx + w]

    use_scale = scale_range[0] < 1.0 or scale_range[1] > 1.0
    use_rot = rotate_deg > 0.0
    if use_scale or use_rot:
        scale = 1.0
        if use_scale:
            scale = float(torch.empty(1, device=out.device).uniform_(scale_range[0], scale_range[1]).item())
        angle = 0.0
        if use_rot:
            angle = float(torch.empty(1, device=out.device).uniform_(-rotate_deg, rotate_deg).item()) * math.pi / 180.0

        cos_a = math.cos(angle) / scale
        sin_a = math.sin(angle) / scale
        aspect = w / max(h, 1)
        theta = torch.tensor(
            [[[cos_a, -sin_a / aspect, 0.0], [sin_a * aspect, cos_a, 0.0]]],
            dtype=out.dtype,
            device=out.device,
        )
        grid = F.affine_grid(theta, size=out.size(), align_corners=False)
        out = F.grid_sample(out, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    return out


def compute_spatial_objective(
    act: torch.Tensor,
    target_idx: int,
    mode: Literal["mean", "center", "contrast"],
    border_frac: float = 0.10,
    contrast_weight: float = 0.5,
) -> torch.Tensor:
    """Calcola lo scalare da massimizzare su una mappa 4D [1, C, h, w] di FCN."""
    if act.ndim != 4:
        raise ValueError(f"Attesa mappa 4D [B, C, H, W], ottenuta shape {tuple(act.shape)}")
    _, n_ch, h, w = act.shape
    if not (0 <= target_idx < n_ch):
        raise IndexError(f"target_idx={target_idx} fuori range [0, {n_ch - 1}]")

    if mode == "center":
        return act[0, target_idx, h // 2, w // 2]

    mh = min(int(round(h * border_frac)), max(0, (h - 2) // 2)) if h >= 6 else 0
    mw = min(int(round(w * border_frac)), max(0, (w - 2) // 2)) if w >= 6 else 0
    region = act[:, :, mh : h - mh, mw : w - mw]
    target_val = region[0, target_idx].mean()

    if mode == "mean" or n_ch == 1:
        return target_val

    if mode == "contrast":
        other_idx = [i for i in range(n_ch) if i != target_idx]
        others = region[0, other_idx]
        competitor = torch.logsumexp(others, dim=0).mean()
        return target_val - contrast_weight * competitor

    raise ValueError(f"Modalità objective sconosciuta: {mode}")


class ActivationMaximization:
    """Ottimizzatore Activation Maximization per layer intermedi e output di FCN-8s / FCN-32s."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.device = next(model.parameters()).device
        self.mean = torch.tensor(xai_conf.IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(xai_conf.IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

    def _resolve_pre_relu_layer(self, layer_name: str) -> str | None:
        """Restituisce il layer pre-ReLU associato (se esiste) per uscire da eventuali zone morte ReLU."""
        modules = dict(self.model.named_modules())
        if layer_name.startswith("backbone.features.") and isinstance(modules.get(layer_name), nn.ReLU):
            idx = int(layer_name.split(".")[-1])
            prev_name = f"backbone.features.{idx - 1}"
            if prev_name in modules:
                return prev_name
        if layer_name == "head.drop6" and "head.fc6" in modules:
            return "head.fc6"
        if layer_name == "head.drop7" and "head.fc7" in modules:
            return "head.fc7"
        return None

    def _build_param(self, cfg: ActivationMaximizationConfig) -> nn.Module:
        h, w = cfg.input_size
        if cfg.param_mode == "fourier":
            return _FourierImageParam(
                h, w, cfg.fft_decay_power, cfg.init_std,
                cfg.color_decorrelate, cfg.chroma_scale, self.device,
            )
        if cfg.param_mode == "pixel":
            return _PixelImageParam(h, w, cfg.init_std, self.device)
        raise ValueError(f"param_mode non valido: {cfg.param_mode}")

    def _normalize(self, img_01: torch.Tensor) -> torch.Tensor:
        return (img_01 - self.mean) / self.std

    def maximize(
        self,
        layer_name: str,
        target_idx: int,
        cfg: ActivationMaximizationConfig | None = None,
    ) -> AMResult:
        """Sintetizza l'immagine che massimizza il filtro/classe `target_idx` in `layer_name`.

        Usare `layer_name="output"` per ottimizzare direttamente i logit finali restituiti da `model(x)`.
        """
        cfg = cfg or ActivationMaximizationConfig()
        gen_cpu = torch.Generator().manual_seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.seed)
        _ = gen_cpu

        param_mod = self._build_param(cfg)
        optimizer = torch.optim.Adam(param_mod.parameters(), lr=cfg.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(cfg.steps, 1), eta_min=cfg.lr * 0.1
        )

        history: dict[str, list[float]] = {"objective": [], "tv_loss": [], "l2_loss": [], "total_loss": []}
        use_hook = layer_name != "output"
        pre_layer_name = self._resolve_pre_relu_layer(layer_name) if use_hook else None

        hook_ctx = FeatureHook(self.model, layer_name) if use_hook else None
        pre_hook_ctx = FeatureHook(self.model, pre_layer_name) if pre_layer_name is not None else None
        act_shape: tuple[int, ...] = ()

        try:
            hook = hook_ctx.__enter__() if hook_ctx is not None else None
            pre_hook = pre_hook_ctx.__enter__() if pre_hook_ctx is not None else None
            for step in range(cfg.steps):
                optimizer.zero_grad()
                img_01, raw_logits = param_mod()
                x_norm = self._normalize(img_01)

                # Riduce progressivamente l'ampiezza della trasformazione negli ultimi step per nitidezza.
                progress = step / max(cfg.steps - 1, 1)
                decay = 0.25 if progress > 0.85 else 1.0
                x_aug = apply_transformation_robustness(
                    x_norm,
                    jitter_px=int(round(cfg.jitter_px * decay)),
                    scale_range=cfg.scale_range if decay == 1.0 else (1.0, 1.0),
                    rotate_deg=cfg.rotate_deg * decay,
                )

                out = self.model(x_aug)
                act = hook.activation if hook is not None else out
                if act is None:
                    raise RuntimeError(f"Il layer '{layer_name}' non è stato attraversato durante forward.")
                act_shape = tuple(act.shape)

                obj = compute_spatial_objective(
                    act,
                    target_idx=target_idx,
                    mode=cfg.objective_mode,
                    border_frac=cfg.border_frac,
                    contrast_weight=cfg.contrast_weight,
                )

                # Se il neurone ReLU parte a 0 (gradiente nullo), usa il corrispondente logit pre-ReLU finché non supera 0.
                obj_for_grad = obj
                if pre_hook is not None and pre_hook.activation is not None and float(obj.item()) <= 1e-7:
                    obj_for_grad = compute_spatial_objective(
                        pre_hook.activation,
                        target_idx=target_idx,
                        mode=cfg.objective_mode,
                        border_frac=cfg.border_frac,
                        contrast_weight=cfg.contrast_weight,
                    )

                tv = total_variation_loss(img_01)
                l2 = ((img_01 - 0.5) ** 2).mean()
                logit_l2 = (raw_logits ** 2).mean()
                loss = -obj_for_grad + cfg.tv_weight * tv + cfg.l2_weight * l2 + cfg.logit_l2_weight * logit_l2

                loss.backward()
                optimizer.step()
                scheduler.step()

                history["objective"].append(float(obj.item()))
                history["tv_loss"].append(float(tv.item()))
                history["l2_loss"].append(float(l2.item()))
                history["total_loss"].append(float(loss.item()))
        finally:
            if pre_hook_ctx is not None:
                pre_hook_ctx.__exit__(None, None, None)
            if hook_ctx is not None:
                hook_ctx.__exit__(None, None, None)

        with torch.no_grad():
            final_01, _ = param_mod()
            final_01 = final_01.clamp(0.0, 1.0)
            final_norm = self._normalize(final_01).detach().cpu()
            image_np = final_01[0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)

        return AMResult(
            image_np=image_np,
            image_tensor=final_norm,
            history=history,
            initial_activation=history["objective"][0] if history["objective"] else 0.0,
            final_activation=history["objective"][-1] if history["objective"] else 0.0,
            layer_name=layer_name,
            target_idx=target_idx,
            activation_shape=act_shape,
        )
