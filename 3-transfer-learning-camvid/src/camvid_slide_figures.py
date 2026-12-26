"""Figure per le slide del punto 3 (una per concetto, leggibili proiettate), come slide_figures.py del punto 1.

Uso: python camvid_slide_figures.py   (risultati in outputs/figures_slides_es3/, solo CPU)

Non tocca le figure della relazione (camvid_figures.py -> outputs/figures_es3/) e riusa le run già finite.

Produce:
  variants.png            le quattro varianti: pesi di partenza, parti allenate e parti ferme
  weight_transfer.png     da 19 classi Cityscapes a 11 CamVid (linea piena = pesi della testa copiati)
  pred_gt_no_ft.png       senza fine-tuning: pixel predetti / pixel veri per classe
  val_miou_init.png       mIoU di validazione per epoca, ImageNet contro Cityscapes
  iou_<a>_vs_<b>.png      IoU di test per classe, due varianti alla volta
  scene_<variante>.png    immagine | ground truth | predizione, sempre la stessa scena
  scene_all.png, zoom_all.png   confronto finale: scena intera e ingrandimento sul ciclista
  miou_summary.png        mIoU di test delle quattro varianti
"""
import csv
import json

import matplotlib

matplotlib.use("Agg")  # salva i grafici su file senza aprire finestre
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyBboxPatch

import camvid_conf as conf
from camvid_dataset import CamVidDataset, collect_split
from camvid_engine import MODELS, load_cityscapes_model
from camvid_figures import RUN_COLORS, RUNS, class_scores, pick_test_images, zoom_box
from camvid_transforms import get_val_transforms
from camvid_utils import cityscapes_to_camvid_index, decode_segmap, to_camvid_soft

# ------------------------------------------------------------------ parametri
OUT_DIR = conf.OUTPUT_DIR / "figures_slides_es3"
SCENE_RANK = 1  # seconda immagine di test per pixel di classi piccole: strada con ciclisti in primo piano

# Etichetta di file -> nome breve in figura (cartelle e colori sono quelli di camvid_figures.RUNS)
NAMES = {"zero_shot": "Senza fine-tuning", "imagenet": "Da ImageNet", "cityscapes": "Da Cityscapes",
         "cityscapes_freeze_conv": "Da Cityscapes, conv congelati"}
FILE_TAGS = {"zero_shot": "no_ft", "imagenet": "imagenet", "cityscapes": "cityscapes",
             "cityscapes_freeze_conv": "freeze_conv"}
RUN_DIRS = {tag: run_dir for _, run_dir, tag in RUNS.values()}
COLORS = {tag: color for (_, _, tag), color in zip(RUNS.values(), RUN_COLORS)}

INK, MUTED, GRID = "#222222", "#666666", "#dddddd"
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED})


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT_DIR / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ schemi
def draw_box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str, color: str, size: int = 15) -> None:
    """Blocco centrato in (x, y)."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=color, edgecolor=INK, linewidth=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=size)


def plot_variants() -> None:
    """Una riga per variante; colore = la parte si allena su CamVid, grigio = resta ferma."""
    trained, still = "#a9e0cb", "#e4e4e4"
    # nome -> (pesi di partenza, conv allenati, fc6/fc7 allenati, teste, teste allenate)
    rows = [("Senza fine-tuning", "Cityscapes", False, False, "19 classi,\naccorpate in 11", False),
            ("Da ImageNet", "ImageNet", True, True, "11 classi,\nnuove (zero)", True),
            ("Da Cityscapes", "Cityscapes", True, True, "11 classi,\nda Cityscapes", True),
            ("Da Cityscapes,\nconv congelati", "Cityscapes", False, True, "11 classi,\nda Cityscapes", True)]
    fig, ax = plt.subplots(figsize=(16, 7.6))
    for x, title in ((4.6, "pesi di partenza"), (7.6, "conv1–conv5"), (10.4, "fc6, fc7"), (13.2, "teste (score)")):
        ax.text(x, 4.75, title, ha="center", fontsize=16, color=MUTED)
    for i, (name, start, conv, fc, heads, heads_on) in enumerate(rows):
        y = 4 - 1.15 * i
        ax.text(0.1, y, name, va="center", fontsize=18, fontweight="bold")
        ax.text(4.6, y, start, ha="center", va="center", fontsize=17)
        draw_box(ax, 7.6, y, 2.4, 0.85, "allenati" if conv else "fermi", trained if conv else still)
        draw_box(ax, 10.4, y, 2.4, 0.85, "allenati" if fc else "fermi", trained if fc else still)
        draw_box(ax, 13.2, y, 2.6, 0.85, heads, trained if heads_on else still)
    draw_box(ax, 6.7, -0.35, 0.45, 0.32, "", trained)
    ax.text(7.05, -0.35, "si allena su CamVid", va="center")
    draw_box(ax, 10.5, -0.35, 0.45, 0.32, "", still)
    ax.text(10.85, -0.35, "resta fermo", va="center")
    ax.set(xlim=(0, 14.6), ylim=(-0.65, 5.1))
    ax.axis("off")
    save(fig, "variants.png")


def plot_weight_transfer() -> None:
    """Accorpamento 19 -> 11. Linea piena: classe rappresentante, i cui pesi di testa si copiano (varianti 3 e 3b).
    Linea tratteggiata: classe accorpata solo nella conversione delle predizioni (senza fine-tuning)."""
    # Classi Cityscapes ordinate per classe CamVid di arrivo: le linee non si incrociano
    pairs = [(src, dst) for dst in conf.CLASS_NAMES for src in conf.CITYSCAPES_CLASS_NAMES
             if conf.CITYSCAPES_TO_CAMVID[src] == dst]
    fig, ax = plt.subplots(figsize=(11, 10.5))
    y_src = {src: -i for i, (src, _) in enumerate(pairs)}
    for dst in conf.CLASS_NAMES:
        group = [src for src, d in pairs if d == dst]
        y = np.mean([y_src[src] for src in group])  # al centro del suo gruppo
        for src in group:
            copied = conf.CITYSCAPES_REPRESENTATIVE[dst] == src
            ax.plot([3.0, 7.0], [y_src[src], y], "-" if copied else "--", color="#eb6834" if copied else "#999999",
                    linewidth=2.8 if copied else 1.6, zorder=0)
            draw_box(ax, 1.75, y_src[src], 2.5, 0.78, src, "#f6c9ae" if copied else "white")
        draw_box(ax, 8.25, y, 2.5, 0.78, dst, "#f6c9ae")
    ax.text(1.75, 0.85, "Cityscapes (19)", ha="center", fontsize=18, fontweight="bold")
    ax.text(8.25, 0.85, "CamVid (11)", ha="center", fontsize=18, fontweight="bold")
    ax.plot([], [], "-", color="#eb6834", linewidth=2.8, label="pesi della testa copiati")
    ax.plot([], [], "--", color="#999999", linewidth=1.6, label="accorpata, pesi non copiati")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False)
    ax.set(xlim=(0.3, 9.7), ylim=(-len(pairs) + 0.4, 1.4))
    ax.axis("off")
    save(fig, "weight_transfer.png")


# ------------------------------------------------------------------ grafici dai file delle run
def plot_pred_gt(m: dict) -> None:
    """Pixel predetti / pixel veri per classe, dalla più sovra-predetta alla più sotto-predetta."""
    ratio = class_scores(m)["pred_gt"]
    order = np.argsort(ratio)  # barh disegna dal basso
    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.barh(range(len(order)), ratio[order], color=COLORS["zero_shot"], height=0.72)
    for y, i in enumerate(order):
        ax.text(ratio[i] / 2, y, f"{ratio[i]:.2f}", ha="center", va="center", fontsize=13)
    ax.axvline(1.0, color=INK, linewidth=1.2, linestyle="--")  # 1 = predetta tanto quanto c'è davvero
    ax.set_yticks(range(len(order)), [conf.CLASS_NAMES[i] for i in order])
    ax.set(xlabel="pixel predetti / pixel veri (test)")
    ax.tick_params(axis="y", length=0)
    save(fig, "pred_gt_no_ft.png")


def plot_val_miou() -> None:
    """Curve di validazione di ImageNet e Cityscapes, con il valore della prima epoca."""
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for tag, y_offset in (("imagenet", -8), ("cityscapes", 2)):
        with open(RUN_DIRS[tag] / "log.csv", newline="") as f:
            log = list(csv.DictReader(f))
        epochs, miou = [int(r["epoch"]) for r in log], [float(r["val_miou"]) for r in log]
        ax.plot(epochs, miou, color=COLORS[tag], linewidth=2.5, label=f"{NAMES[tag]} (massimo {max(miou):.3f})")
        ax.plot(1, miou[0], "o", color=COLORS[tag], markersize=10, clip_on=False)
        ax.annotate(f"{miou[0]:.3f}", (1, miou[0]), xytext=(-10, y_offset), textcoords="offset points", ha="right")
    ax.set(xlabel="epoca", ylabel="mIoU di validazione", xlim=(-14, 101), ylim=(0.6, 0.81))
    ax.set_xticks([1, 20, 40, 60, 80, 100])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.legend(loc="lower right", frameon=False)
    save(fig, "val_miou_init.png")


def plot_iou_pair(metrics: dict[str, dict], before: str, after: str) -> None:
    """IoU di test per classe di due varianti, con la differenza scritta sopra le barre."""
    iou = [class_scores(metrics[tag])["iou"] for tag in (before, after)]
    x = np.arange(conf.N_CLASSES)
    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    for tag, values, offset in zip((before, after), iou, (-0.2, 0.2)):
        ax.bar(x + offset, values, 0.37, color=COLORS[tag], label=f"{NAMES[tag]}: mIoU {metrics[tag]['miou']:.3f}")
    for i, (a, b) in enumerate(zip(*iou)):
        ax.text(i, max(a, b) + 0.015, f"{b - a:+.3f}", ha="center", fontsize=14)
    ax.set_xticks(x, conf.CLASS_NAMES, rotation=30, ha="right")
    ax.set(ylabel="IoU di test", ylim=(0, 1.05))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    save(fig, f"iou_{FILE_TAGS[before]}_vs_{FILE_TAGS[after]}.png")


def plot_miou_summary(metrics: dict[str, dict]) -> None:
    """mIoU di test delle quattro varianti, dalla peggiore alla migliore."""
    tags = sorted(NAMES, key=lambda tag: metrics[tag]["miou"])
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(range(len(tags)), [metrics[t]["miou"] for t in tags], 0.68, color=[COLORS[t] for t in tags])
    for i, t in enumerate(tags):
        ax.text(i, metrics[t]["miou"] + 0.012, f"{metrics[t]['miou']:.3f}", ha="center", fontsize=20, fontweight="bold")
    ax.set_xticks(range(len(tags)), [NAMES[t].replace(", ", ",\n") for t in tags])
    ax.set(ylabel="mIoU di test", ylim=(0, 0.85))
    ax.tick_params(axis="x", length=0)
    save(fig, "miou_summary.png")


# ------------------------------------------------------------------ esempi
@torch.no_grad()
def predict(tag: str, img: torch.Tensor) -> np.ndarray:
    """Classi CamVid predette su CPU (senza fine-tuning: rete a 19 classi, accorpate in modo soft)."""
    if tag == "zero_shot":
        logits = load_cityscapes_model().cpu().eval()(img[None])
        return to_camvid_soft(logits, cityscapes_to_camvid_index(conf.CITYSCAPES_CLASS_NAMES))[0].numpy()
    model = MODELS[conf.MODEL](conf.N_CLASSES, pretrained=False)
    model.load_state_dict(torch.load(RUN_DIRS[tag] / "best.pth", map_location="cpu", weights_only=True))
    return model.eval()(img[None]).argmax(dim=1)[0].numpy()


def plot_panels(panels: dict[str, np.ndarray], file_name: str) -> None:
    """Pannelli affiancati, tre per riga."""
    n_rows = -(-len(panels) // 3)
    h, w = next(iter(panels.values())).shape[:2]
    fig, axes = plt.subplots(n_rows, 3, figsize=(15.6, (5.2 * h / w + 0.5) * n_rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, panel) in zip(axes.flat, panels.items()):
        ax.imshow(panel, interpolation="nearest")
        ax.set_title(title, fontsize=17)
    fig.tight_layout()
    save(fig, file_name)


def plot_scenes() -> None:
    """Stessa scena e stesso ritaglio per tutte le varianti."""
    images, masks = collect_split(conf.DATA_ROOT / "test", conf.DATA_ROOT / "test_labels")
    ds = CamVidDataset(images, masks, get_val_transforms(height=conf.IMG_HEIGHT, width=conf.IMG_WIDTH))
    index = pick_test_images(ds)[SCENE_RANK]
    print("Scena scelta:", images[index].name)
    img, mask = ds[index]
    mask = mask.numpy()
    image = np.clip(img.permute(1, 2, 0).numpy() * conf.IMAGENET_STD + conf.IMAGENET_MEAN, 0, 1)
    base = {"Immagine": image, "Ground truth": decode_segmap(mask)}
    preds = {tag: decode_segmap(predict(tag, img)) for tag in NAMES}
    for tag, pred in preds.items():
        plot_panels({**base, NAMES[tag]: pred}, f"scene_{FILE_TAGS[tag]}.png")
    panels = {**base, **{NAMES[tag]: pred for tag, pred in preds.items()}}
    plot_panels(panels, "scene_all.png")
    box = zoom_box(mask)
    plot_panels({title: panel[box] for title, panel in panels.items()}, "zoom_all.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_variants()
    plot_weight_transfer()

    metrics = {tag: json.loads((RUN_DIRS[tag] / "test_metrics.json").read_text()) for tag in NAMES}
    plot_pred_gt(metrics["zero_shot"])
    plot_val_miou()
    plot_iou_pair(metrics, "zero_shot", "cityscapes")  # stessi pesi di partenza: isola l'effetto del fine-tuning
    plot_iou_pair(metrics, "imagenet", "cityscapes")
    plot_iou_pair(metrics, "cityscapes", "cityscapes_freeze_conv")
    plot_miou_summary(metrics)
    plot_scenes()
    print(f"Figure salvate in {OUT_DIR}")


if __name__ == "__main__":
    main()
