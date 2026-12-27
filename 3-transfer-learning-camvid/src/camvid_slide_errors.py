"""Esempi di confronto e analisi degli errori per le slide del punto 3 (completa camvid_slide_figures.py).

Uso: python camvid_slide_errors.py   (risultati in outputs/figures_slides_es3/)
La prima volta analizza tutto il test con le quattro varianti (GPU, circa 2 minuti) e salva error_analysis.json;
poi riusa quel file e gira su CPU. Per rifare l'analisi si cancella il json.

Produce:
  compare_no_ft.png            immagine | ground truth | senza fine-tuning | da Cityscapes
  compare_init.png             immagine | ground truth | da ImageNet | da Cityscapes (ritagli)
  compare_freeze.png           immagine | ground truth | da Cityscapes | conv congelati (ritagli)
  errors_border_interior.png   tasso di errore vicino ai bordi e all'interno degli oggetti, per variante
  miou_dark_sequence.png       mIoU sulla sequenza buia (0001TP) e sulle altre tre
  lr_choice.png                babysitting: mIoU di val dopo 10 epoche al variare della learning rate
  sequence_mix.png             quante immagini di ogni sequenza in train, val e test
  unresolved.png               esempi di errori rimasti nella variante migliore
"""
import json
from collections import Counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

import camvid_conf as conf
from camvid_dataset import CamVidDataset, collect_split
from camvid_engine import MODELS, load_cityscapes_model
from camvid_slide_figures import COLORS, GRID, NAMES, OUT_DIR, RUN_DIRS, save
from camvid_transforms import get_val_transforms
from camvid_utils import cityscapes_to_camvid_index, decode_segmap, to_camvid_soft

# ------------------------------------------------------------------ parametri
ANALYSIS_FILE = OUT_DIR / "error_analysis.json"
BORDER = 5             # "bordo" = entro 5 pixel dal confine tra due classi (immagine 720x960)
DARK_SEQ = "0001TP"    # sequenza girata con poca luce
SEQUENCES = {"0001TP": "0001TP (buia)", "0006R0": "0006R0", "0016E5": "0016E5", "Seq05VD": "Seq05VD"}

# Scene scelte a mano fra quelle in cui l'effetto è più grande: illustrano, non misurano.
# nome dell'immagine -> angolo (riga, colonna) del ritaglio; None = immagine intera
CROP = (360, 480)
NO_FT = {"0001TP_009660": None, "0001TP_008610": None}
INIT = {"0001TP_008460": (270, 100), "Seq05VD_f04770": (250, 480)}
FREEZE = {"0001TP_008640": (300, 0), "0001TP_008280": (300, 60)}
UNRESOLVED = {"0001TP_008910": None, "Seq05VD_f04170": None, "0016E5_06000": None}


def sequence(stem: str) -> str:
    return stem.split("_")[0]


def load_net(tag: str) -> torch.nn.Module:
    if tag == "zero_shot":
        return load_cityscapes_model().cpu().eval()
    model = MODELS[conf.MODEL](conf.N_CLASSES, pretrained=False)
    model.load_state_dict(torch.load(RUN_DIRS[tag] / "best.pth", map_location="cpu", weights_only=True))
    return model.eval()


def predict(net: torch.nn.Module, tag: str, img: torch.Tensor) -> np.ndarray:
    """Classi CamVid predette (senza fine-tuning: 19 classi accorpate in 11 in modo soft)."""
    logits = net(img[None]).float()
    if tag == "zero_shot":
        return to_camvid_soft(logits, cityscapes_to_camvid_index(conf.CITYSCAPES_CLASS_NAMES).to(img.device))[0].cpu().numpy()
    return logits.argmax(dim=1)[0].cpu().numpy()


# ------------------------------------------------------------------ analisi su tutto il test
def mean_iou(cm: np.ndarray) -> float:
    tp = np.diag(cm)
    return float(np.nanmean(tp / (cm.sum(axis=0) + cm.sum(axis=1) - tp)))


@torch.inference_mode()
def analyze_test(ds: CamVidDataset, stems: list[str]) -> dict:
    """Errori ai bordi e all'interno, e mIoU sulla sequenza buia e sulle altre, per ogni variante."""
    nets = {tag: load_net(tag).half().cuda() for tag in NAMES}
    errors, pixels = {tag: np.zeros(2) for tag in NAMES}, np.zeros(2)  # bordo, interno
    cms = {tag: np.zeros((2, conf.N_CLASSES, conf.N_CLASSES)) for tag in NAMES}  # altre sequenze, sequenza buia
    kernel = np.ones((2 * BORDER + 1, 2 * BORDER + 1), np.uint8)
    for stem, (img, mask) in zip(stems, torch.utils.data.DataLoader(ds, batch_size=None, num_workers=6)):
        mask = mask.numpy().astype(np.uint8)
        valid = mask != conf.IGNORE_INDEX
        border = cv2.dilate(mask, kernel) != cv2.erode(mask, kernel)
        zones = (valid & border, valid & ~border)
        pixels += [z.sum() for z in zones]
        for tag, net in nets.items():
            pred = predict(net, tag, img.cuda().half())
            errors[tag] += [((pred != mask) & z).sum() for z in zones]
            pairs = mask[valid].astype(int) * conf.N_CLASSES + pred[valid]
            cms[tag][int(sequence(stem) == DARK_SEQ)] += np.bincount(
                pairs, minlength=conf.N_CLASSES ** 2).reshape(conf.N_CLASSES, conf.N_CLASSES)
    return {tag: {"border": errors[tag][0] / pixels[0], "interior": errors[tag][1] / pixels[1],
                  "border_share": errors[tag][0] / errors[tag].sum(), "miou": mean_iou(cms[tag].sum(axis=0)),
                  "miou_other": mean_iou(cms[tag][0]), "miou_dark": mean_iou(cms[tag][1])} for tag in NAMES}


# ------------------------------------------------------------------ grafici
def plot_border_interior(analysis: dict) -> None:
    """Due grafici separati: le due grandezze hanno scale diverse."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for ax, zone, title in zip(axes, ("border", "interior"),
                               (f"Vicino ai bordi (entro {BORDER} pixel)", "All'interno degli oggetti")):
        values = [100 * analysis[tag][zone] for tag in NAMES]
        ax.bar(range(len(values)), values, 0.68, color=[COLORS[tag] for tag in NAMES])
        for x, v in enumerate(values):
            ax.text(x, v + max(values) * 0.02, f"{v:.1f}%", ha="center", fontweight="bold")
        ax.set_xticks(range(len(values)), ["Senza\nfine-tuning", "Da\nImageNet", "Da\nCityscapes", "Conv\ncongelati"])
        ax.set(title=title, ylim=(0, max(values) * 1.15), ylabel="pixel sbagliati (test)")
        ax.tick_params(axis="x", length=0)
    fig.tight_layout()
    save(fig, "errors_border_interior.png")


def plot_dark_sequence(analysis: dict, n_dark: int, n_other: int) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.4))
    for k, tag in enumerate(NAMES):
        values = [analysis[tag]["miou_other"], analysis[tag]["miou_dark"]]
        x = np.arange(2) + (k - 1.5) * 0.21
        ax.bar(x, values, 0.19, color=COLORS[tag], label=NAMES[tag])
        for xi, v in zip(x, values):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=14)
    ax.set_xticks([0, 1], [f"altre tre sequenze\n({n_other} immagini)", f"0001TP, buia\n({n_dark} immagini)"])
    ax.set(ylabel="mIoU di test", ylim=(0, 0.9))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.tick_params(axis="x", length=0)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    save(fig, "miou_dark_sequence.png")


def plot_lr_choice() -> None:
    """Confronto delle lr fatto nel babysitting (10 epoche). La lr scelta è la più alta di ogni curva."""
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for tag in ("cityscapes", "imagenet", "cityscapes_freeze_conv"):
        run_dir = RUN_DIRS[tag]
        runs = json.loads((run_dir.with_name(f"babysitting_{run_dir.name}") / "compare_lr.json").read_text())
        runs.sort(key=lambda r: r["lr"])
        lrs, miou = [r["lr"] for r in runs], [r["miou"] for r in runs]
        ax.plot(lrs, miou, "o-", color=COLORS[tag], linewidth=2.5, markersize=8, label=NAMES[tag])
        ax.plot(lrs[-1], miou[-1], "o", color=COLORS[tag], markersize=15)
    ax.axvline(1e-2, color="#999999", linestyle=":", zorder=0)
    ax.text(1.1e-2, 0.45, "a 1e-2 quella\nda Cityscapes\nesplode", fontsize=13, va="center")
    ax.set(xscale="log", xlim=(7e-6, 4e-2), ylim=(0.2, 0.82), xlabel="learning rate",
           ylabel="mIoU di validazione\ndopo 10 epoche")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=13)
    save(fig, "lr_choice.png")


def plot_sequence_mix() -> None:
    """Composizione dei tre split: una barra orizzontale per split, in percentuale."""
    splits = ("train", "val", "test")
    counts = {s: Counter(sequence(p.stem) for p in (conf.DATA_ROOT / s).glob("*.png")) for s in splits}
    fig, ax = plt.subplots(figsize=(12, 3.6))
    for y, split in enumerate(reversed(splits)):
        total, left = sum(counts[split].values()), 0.0
        for (seq, label), color in zip(SEQUENCES.items(), ("#4a4a6a", "#cfd8e3", "#aebfd2", "#8ea6c0")):
            share = 100 * counts[split][seq] / total
            ax.barh(y, share, left=left, height=0.62, color=color, edgecolor="white", linewidth=2,
                    label=label if y == 0 else None)
            ax.text(left + share / 2, y, counts[split][seq], ha="center", va="center", fontsize=14,
                    color="white" if seq == DARK_SEQ else "#222222")
            left += share
    ax.set_yticks(range(3), [f"{s} ({sum(counts[s].values())})" for s in reversed(splits)])
    ax.set(xlabel="% delle immagini (nelle barre: numero di immagini)", xlim=(0, 100))
    ax.tick_params(axis="y", length=0)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    save(fig, "sequence_mix.png")


# ------------------------------------------------------------------ esempi
def stretch(image: np.ndarray) -> np.ndarray:
    """Contrasto allargato, solo per la figura: la rete riceve l'immagine originale."""
    low, high = np.percentile(image, (1, 99))
    return np.clip((image - low) / (high - low), 0, 1) ** 0.8


def plot_rows(rows: list[list[np.ndarray]], titles: list[str], file_name: str) -> None:
    h, w = rows[0][0].shape[:2]
    fig, axes = plt.subplots(len(rows), len(titles), figsize=(5.2 * len(titles), (5.2 * h / w + 0.15) * len(rows)))
    for r, panels in enumerate(rows):
        for c, panel in enumerate(panels):
            axes[r, c].imshow(panel, interpolation="nearest")
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=18)
    fig.tight_layout()
    save(fig, file_name)


@torch.inference_mode()
def plot_examples(ds: CamVidDataset, stems: list[str]) -> None:
    data = {}
    for stem, corner in (NO_FT | INIT | FREEZE | UNRESOLVED).items():
        img, mask = ds[stems.index(stem)]
        image = np.clip(img.permute(1, 2, 0).numpy() * conf.IMAGENET_STD + conf.IMAGENET_MEAN, 0, 1)
        box = (slice(None), slice(None)) if corner is None else tuple(slice(s, s + d) for s, d in zip(corner, CROP))
        data[stem] = {"img": img, "box": box, "image": stretch(image[box]), "mask": mask.numpy()[box]}
    for tag in NAMES:  # una rete alla volta, su CPU
        net = load_net(tag)
        for d in data.values():
            d[tag] = predict(net, tag, d["img"])[d["box"]]

    for scenes, tags, file_name in ((NO_FT, ("zero_shot", "cityscapes"), "compare_no_ft.png"),
                                    (INIT, ("imagenet", "cityscapes"), "compare_init.png"),
                                    (FREEZE, ("cityscapes", "cityscapes_freeze_conv"), "compare_freeze.png"),
                                    (UNRESOLVED, ("cityscapes",), "unresolved.png")):
        rows = [[data[s]["image"], *(decode_segmap(data[s][k]) for k in ("mask", *tags))] for s in scenes]
        plot_rows(rows, ["Immagine", "Ground truth", *(NAMES[t] for t in tags)], file_name)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    images, masks = collect_split(conf.DATA_ROOT / "test", conf.DATA_ROOT / "test_labels")
    stems = [p.stem for p in images]
    ds = CamVidDataset(images, masks, get_val_transforms(height=conf.IMG_HEIGHT, width=conf.IMG_WIDTH))
    if not ANALYSIS_FILE.exists():
        ANALYSIS_FILE.write_text(json.dumps(analyze_test(ds, stems), indent=2, default=float))
    analysis = json.loads(ANALYSIS_FILE.read_text())

    n_dark = sum(sequence(s) == DARK_SEQ for s in stems)
    plot_border_interior(analysis)
    plot_dark_sequence(analysis, n_dark, len(stems) - n_dark)
    plot_lr_choice()
    plot_sequence_mix()
    plot_examples(ds, stems)
    print(f"Figure salvate in {OUT_DIR}")


if __name__ == "__main__":
    main()
