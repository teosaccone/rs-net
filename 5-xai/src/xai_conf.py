"""Configurazione Kaggle-first e risoluzione automatica percorsi/checkpoint per il modulo 5-xai.

Supporta:
- esecuzione su Kaggle (rilevamento automatico /kaggle/working e /kaggle/input);
- esecuzione standalone dentro 5-xai/ o dentro l'intera repository rs-net;
- uso data-free (solo checkpoint) oppure data-driven se Cityscapes è montato in DATA_ROOT.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Evita il tentativo di check versione online di albumentations (critico se Kaggle ha internet disattivato).
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

# ---------------------------------------------------------------------------
# Percorsi repository e rilevamento ambiente Kaggle
# ---------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent          # .../5-xai/src
XAI_ROOT = SRC_DIR.parent                          # .../5-xai
PROJECT_ROOT = XAI_ROOT.parent                     # .../rs-net
MODELS_DIR = XAI_ROOT / "models"                   # .../5-xai/models
FALLBACK_SRC_DIR = PROJECT_ROOT / "1-from-scratch-training" / "src"

for _p in (SRC_DIR, FALLBACK_SRC_DIR):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.append(str(_p))

ON_KAGGLE = Path("/kaggle/working").exists()
KAGGLE_INPUT_DIR = Path("/kaggle/input")
KAGGLE_WORKING_DIR = Path("/kaggle/working")

OUTPUT_DIR = Path(
    os.environ.get(
        "XAI_OUTPUT_DIR",
        str(KAGGLE_WORKING_DIR / "outputs" / "xai" if ON_KAGGLE else PROJECT_ROOT / "outputs" / "xai"),
    )
)

# Import costanti condivise dal conf del progetto (Cityscapes 19 classi, mean/std ImageNet)
import conf as base_conf  # noqa: E402

IMAGENET_MEAN: tuple[float, float, float] = base_conf.IMAGENET_MEAN
IMAGENET_STD: tuple[float, float, float] = base_conf.IMAGENET_STD
CITYSCAPES_CLASS_NAMES: list[str] = list(base_conf.CLASS_NAMES)
CAMVID_CLASS_NAMES: list[str] = [
    "Sky", "Building", "Pole", "Road", "Sidewalk", "Tree",
    "SignSymbol", "Fence", "Car", "Pedestrian", "Bicyclist",
]
SEED: int = base_conf.SEED

# ---------------------------------------------------------------------------
# Layer e classi di riferimento per Activation Maximization
# ---------------------------------------------------------------------------
TARGET_INPUT_SIZE: tuple[int, int] = (256, 256)
SCENE_INPUT_SIZE: tuple[int, int] = (256, 512)  # uguale a conf.CROP_SIZE del training su Cityscapes

# (module_name, short_label, semantic_role)
SELECTED_LAYERS: list[tuple[str, str, str]] = [
    ("backbone.features.3", "conv1_2", "edges_color"),
    ("backbone.features.8", "conv2_2", "corners_microtextures"),
    ("backbone.features.15", "conv3_3", "textures_patterns"),
    ("backbone.features.22", "conv4_3", "object_parts"),
    ("backbone.features.29", "conv5_3", "complex_parts"),
    ("head.drop6", "fc6_relu", "semantic_compositions"),
    ("head.drop7", "fc7_relu", "pre_classifier_abstractions"),
]

# Tutti i layer principali (per la modalità semplificata: singolo neurone centrale del canale 0 di ogni layer)
# (module_name, short_label, stride)
ALL_CENTER_CH0_LAYERS: list[tuple[str, str, int]] = [
    ("backbone.features.1", "conv1_1", 1),
    ("backbone.features.3", "conv1_2", 1),
    ("backbone.features.6", "conv2_1", 2),
    ("backbone.features.8", "conv2_2", 2),
    ("backbone.features.11", "conv3_1", 4),
    ("backbone.features.13", "conv3_2", 4),
    ("backbone.features.15", "conv3_3", 4),
    ("backbone.features.18", "conv4_1", 8),
    ("backbone.features.20", "conv4_2", 8),
    ("backbone.features.22", "conv4_3", 8),
    ("backbone.features.25", "conv5_1", 16),
    ("backbone.features.27", "conv5_2", 16),
    ("backbone.features.29", "conv5_3", 16),
    ("head.drop6", "fc6_relu", 32),
    ("head.drop7", "fc7_relu", 32),
    ("head.score_fr", "score_fr", 32),
    ("output", "output", 1),
]

FCN8S_SKIP_LAYERS: list[tuple[str, str, int]] = [
    ("score_pool4", "score_pool4", 16),
    ("score_pool3", "score_pool3", 8),
]

# Classi rappresentative di Cityscapes: stuff estesi, oggetti compatti, classi sottili (THIN_CLASSES)
SELECTED_CLASS_NAMES: list[str] = [
    "road",
    "building",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "sky",
    "person",
    "car",
]

SKIP_COMPARE_CLASS_NAMES: list[str] = ["building", "car", "pole"]


def get_class_names(n_class: int) -> list[str]:
    """Restituisce i nomi delle classi coerenti con il numero di canali in uscita del checkpoint."""
    if n_class == len(CITYSCAPES_CLASS_NAMES):
        return CITYSCAPES_CLASS_NAMES
    if n_class == len(CAMVID_CLASS_NAMES):
        return CAMVID_CLASS_NAMES
    return [f"class_{i}" for i in range(n_class)]


def find_cityscapes_data_root() -> Path | None:
    """Individua opzionalmente Cityscapes in DATA_ROOT o /kaggle/input (None se assente: modalità data-free)."""
    candidates: list[Path] = []
    env_root = os.environ.get("DATA_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    candidates.extend([
        XAI_ROOT / "data" / "Cityscapes",
        PROJECT_ROOT / "data" / "Cityscapes",
    ])

    if ON_KAGGLE and KAGGLE_INPUT_DIR.exists():
        for left_dir in KAGGLE_INPUT_DIR.rglob("leftImg8bit"):
            if left_dir.is_dir():
                candidates.append(left_dir.parent)

    for root in candidates:
        if (root / "leftImg8bit" / "val").is_dir() and (root / "gtFine" / "val").is_dir():
            return root
    return None


def iter_checkpoint_candidates() -> list[Path]:
    """Raccoglie i possibili file .pth nei percorsi standard (locali o Kaggle), in ordine di priorità."""
    seen: set[Path] = set()
    ordered: list[Path] = []

    def _add(path: Path) -> None:
        resolved = path.resolve()
        if resolved not in seen and path.is_file():
            seen.add(resolved)
            ordered.append(path)

    # 1. Variabili d'ambiente esplicite
    for env_key in ("FCN8S_CKPT", "FCN32S_CKPT"):
        val = os.environ.get(env_key)
        if val:
            _add(Path(val))

    # 2. Su Kaggle cerca prima nei dataset montati (/kaggle/input) e nella working dir
    if ON_KAGGLE:
        for base in (KAGGLE_INPUT_DIR, KAGGLE_WORKING_DIR):
            if base.exists():
                for p in sorted(base.rglob("*.pth")):
                    _add(p)

    # 3. Cartella modelli locale di 5-xai e cartelle outputs del progetto
    for base in (MODELS_DIR, XAI_ROOT, PROJECT_ROOT / "outputs"):
        if base.exists():
            for p in sorted(base.rglob("*.pth")):
                _add(p)

    return ordered
