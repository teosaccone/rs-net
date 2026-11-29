"""Caricamento sicuro, ispezione e preparazione di FCN-8s / FCN-32s per Activation Maximization."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

import xai_conf
from FCN16s import FCN16s
from FCN32s import FCN32s
from FCN8s import FCN8s

MODELS: dict[str, type[nn.Module]] = {
    "fcn32s": FCN32s,
    "fcn16s": FCN16s,
    "fcn8s": FCN8s,
}


def get_device(preferred: str | None = None) -> torch.device:
    """Seleziona CUDA se disponibile (es. GPU Kaggle) oppure CPU."""
    if preferred is not None:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_state_dict(raw_obj: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Estrae lo state_dict sia da file best.pth (puro OrderedDict) sia da checkpoint wrappati."""
    meta: dict[str, Any] = {}
    if isinstance(raw_obj, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            if key in raw_obj and isinstance(raw_obj[key], dict):
                meta = {k: v for k, v in raw_obj.items() if k != key and not isinstance(v, dict)}
                return raw_obj[key], meta
        return raw_obj, meta
    raise TypeError(f"Formato checkpoint non supportato: {type(raw_obj).__name__}")


def _infer_arch_from_keys(state_dict: dict[str, torch.Tensor]) -> str:
    if "score_pool3.weight" in state_dict:
        return "fcn8s"
    if "score_pool4.weight" in state_dict:
        return "fcn16s"
    if "head.upscore.weight" in state_dict:
        return "fcn32s"
    raise KeyError("Impossibile riconoscere l'architettura FCN dalle chiavi dello state_dict.")


def inspect_checkpoint(ckpt_path: str | Path) -> dict[str, Any]:
    """Verifica integrità, architettura e numero di classi di un checkpoint .pth."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint non trovato: {path}")

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise RuntimeError(f"Checkpoint vuoto (0 byte): {path}")

    try:
        try:
            raw_obj = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            raw_obj = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(
            f"Impossibile leggere il checkpoint '{path}' ({size_bytes:,} byte). "
            f"Il file potrebbe essere troncato o corrotto: {exc}"
        ) from exc

    state_dict, extra_meta = extract_state_dict(raw_obj)
    if "head.score_fr.weight" not in state_dict:
        raise KeyError(f"Chiave 'head.score_fr.weight' assente in '{path}': non è un checkpoint FCN valido.")

    arch = _infer_arch_from_keys(state_dict)
    n_class = int(state_dict["head.score_fr.weight"].shape[0])
    dtype = str(state_dict["head.score_fr.weight"].dtype)
    return {
        "path": path,
        "size_bytes": size_bytes,
        "arch": arch,
        "n_class": n_class,
        "class_names": xai_conf.get_class_names(n_class),
        "n_tensors": len(state_dict),
        "dtype": dtype,
        "extra_meta": extra_meta,
    }


def load_fcn_model(
    ckpt_path: str | Path,
    expected_arch: str | None = None,
    device: torch.device | str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Carica FCN32s/FCN8s e la prepara in modalità sicura per Activation Maximization."""
    info = inspect_checkpoint(ckpt_path)
    arch = info["arch"]
    if expected_arch is not None and arch != expected_arch:
        raise ValueError(
            f"Architettura inattesa per '{ckpt_path}': trovato '{arch}', atteso '{expected_arch}'."
        )

    dev = get_device(str(device) if isinstance(device, torch.device) else device)
    raw_obj = torch.load(info["path"], map_location="cpu", weights_only=False)
    state_dict, _ = extract_state_dict(raw_obj)

    model = MODELS[arch](n_class=info["n_class"], pretrained=False)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(dev).float().eval()

    # Disabilita gradienti sui pesi e disattiva ReLU inplace per evitare conflitti autograd sui forward hook.
    for param in model.parameters():
        param.requires_grad_(False)
    for mod in model.modules():
        if isinstance(mod, nn.ReLU):
            mod.inplace = False

    info["device"] = str(dev)
    return model, info


def discover_checkpoints(
    fcn8s_ckpt: str | Path | None = None,
    fcn32s_ckpt: str | Path | None = None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Trova automaticamente i checkpoint validi di FCN-8s e FCN-32s su Kaggle o in locale.

    Restituisce (found_dict, warnings_list), dove found_dict ha le chiavi trovate ('fcn8s', 'fcn32s').
    """
    found: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    explicit = {"fcn8s": fcn8s_ckpt, "fcn32s": fcn32s_ckpt}
    for arch, path in explicit.items():
        if path is not None:
            info = inspect_checkpoint(path)
            if info["arch"] != arch:
                raise ValueError(f"Il file '{path}' contiene '{info['arch']}', non '{arch}'.")
            found[arch] = info

    if len(found) == 2:
        return found, warnings

    for candidate in xai_conf.iter_checkpoint_candidates():
        if len(found) == 2:
            break
        try:
            info = inspect_checkpoint(candidate)
        except Exception as exc:
            warnings.append(f"Scartato '{candidate}': {exc}")
            continue

        arch = info["arch"]
        if arch in ("fcn8s", "fcn32s") and arch not in found:
            found[arch] = info

    return found, warnings
