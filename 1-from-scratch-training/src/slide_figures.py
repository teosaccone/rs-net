"""Figure per le slide del punto 1 (una per concetto, leggibili proiettate).

Uso: python slide_figures.py   (risultati in outputs/figures_slides/, solo CPU: poco più di un minuto)

Non tocca le figure della relazione (figures.py -> outputs/figures/) e riusa le run già finite.

Produce:
  class_freq_cityscapes.png, class_freq_camvid.png   % di pixel per classe nel training set
  arch_fcn32s.png, arch_fcn16s.png, arch_fcn8s.png   schemi con la stessa grafica, un ramo in più ogni volta
  scene.png                       la scena intera, con il riquadro dell'ingrandimento
  zoom_fcn32s.png ... zoom_all.png  stesso ingrandimento: una slide per rete, più il confronto finale
  iou_scratch_vs_imagenet.png, iou_32s_vs_16s.png, iou_16s_vs_8s.png   IoU per classe, due run alla volta
  dice_pred_gt.png                pixel predetti / pixel veri con e senza Dice (classi sottili)
  dice_weight.png                 scelta del peso del Dice (val, 5 epoche)
  miou_summary.png                mIoU di test delle quattro tappe
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")  # salva i grafici su file senza aprire finestre
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

import conf
from dataset import CityscapeDataset, split_train_val_test
from engine import MODELS
from figures import RUN_COLORS, RUNS, load_test_metrics, scores_per_class, zoom_box
from transforms import get_val_transforms
from utils import decode_segmap, encode_mask

# I moduli del punto 3 hanno il prefisso camvid_: non si scontrano con quelli di questa cartella
sys.path.append(str(conf.PROJECT_ROOT / "3-transfer-learning-camvid" / "src"))
import camvid_conf
from camvid_dataset import collect_split
from camvid_utils import encode_mask as encode_camvid_mask

# ------------------------------------------------------------------ parametri
OUT_DIR = conf.OUTPUT_DIR / "figures_slides"
DICE_WEIGHT_RESULTS = conf.OUTPUT_DIR / "dice_weight_test_fcn16s" / "results.json"

COLORS = dict(zip(RUNS, RUN_COLORS))  # stesso colore per run delle figure della relazione
THIN_CLASSES = [5, 6, 7]              # pole, traffic light, traffic sign
SCENE_RANK = 2                        # terza immagine di test per pixel sottili: ciclista e paletti

# Reti mostrate negli ingrandimenti: nome del file -> nome in RUNS
ZOOM_RUNS = {"fcn32s": "FCN-32s", "fcn16s": "FCN-16s", "fcn16s_dice": "FCN-16s + Dice", "fcn8s_dice": "FCN-8s + Dice"}

INK, MUTED, GRID = "#222222", "#666666", "#dddddd"
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED})


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT_DIR / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ frequenza delle classi
def count_cityscapes(path) -> np.ndarray:
    """Pixel per classe in una maschera di Cityscapes (l'ultima voce, 255, sono i pixel ignorati)."""
    return np.bincount(encode_mask(np.array(Image.open(path))).ravel(), minlength=256)


def count_camvid(path) -> np.ndarray:
    return np.bincount(encode_camvid_mask(np.array(Image.open(path).convert("RGB"))).ravel(), minlength=256)


def plot_class_freq(counts: np.ndarray, class_names: list[str], file_name: str) -> None:
    """Barre orizzontali con la % dei pixel validi, dalla classe più frequente alla più rara (scala lineare)."""
    freq = 100 * counts / counts.sum()
    order = np.argsort(freq)  # barh disegna dal basso: la più frequente finisce in alto
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(class_names) + 1.2))
    ax.barh(range(len(order)), freq[order], color="#2a78d6", height=0.72)
    for y, i in enumerate(order):
        ax.text(freq[i] + 0.4, y, f"{freq[i]:.1f}%" if freq[i] >= 1 else f"{freq[i]:.2f}%", va="center", fontsize=13)
    ax.set_yticks(range(len(order)), [class_names[i] for i in order])
    ax.set(xlabel="% dei pixel validi (training set)", xlim=(0, freq.max() * 1.12))
    ax.tick_params(length=0)
    save(fig, file_name)


# ------------------------------------------------------------------ schemi delle architetture
ENC, HEAD, SKIP4, SKIP3, UP = "#c9d6e8", "#f6c9ae", "#a9e0cb", "#f7d98b", "#e4e4e4"
Y_MAIN, Y_SKIP4, Y_SKIP3 = 5.0, 2.6, 0.7  # altezza del ramo principale e dei due skip


def draw_box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str, color: str) -> None:
    """Blocco centrato in (x, y)."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=color, edgecolor=INK, linewidth=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=14)


def draw_arrow(ax: plt.Axes, *points: tuple[float, float]) -> None:
    """Freccia spezzata lungo i punti dati."""
    if len(points) > 2:
        ax.plot(*zip(*points[:-1]), color=INK, linewidth=1.6, solid_joinstyle="round")
    ax.annotate("", xy=points[-1], xytext=points[-2],
                arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=1.6, shrinkA=0, shrinkB=0))


def draw_sum(ax: plt.Axes, x: float) -> None:
    ax.plot(x, Y_MAIN, "o", markersize=25, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.5)
    ax.text(x, Y_MAIN - 0.02, "+", ha="center", va="center", fontsize=18)


def plot_architecture(model: str) -> None:
    """Schema della rete. I blocchi comuni stanno sempre nello stesso posto: si vede solo cosa si aggiunge."""
    fig, ax = plt.subplots(figsize=(22, 9))
    # Encoder: x, altezza del blocco, nome, canali, dimensione della mappa (ingresso 512x1024)
    encoder = [(2.0, 3.0, "conv1", 64, "256×512"), (3.3, 2.6, "conv2", 128, "128×256"),
               (4.6, 2.2, "conv3", 256, "64×128"), (5.9, 1.8, "conv4", 512, "32×64"),
               (7.2, 1.4, "conv5", 512, "16×32")]
    draw_box(ax, 0.55, Y_MAIN, 1.2, 3.4, "immagine\n512×1024", "white")
    prev = 1.15
    for i, (x, h, name, channels, size) in enumerate(encoder):
        draw_box(ax, x, Y_MAIN, 0.95, h, f"{name}\n+ pool{i + 1}\n{channels} ch", ENC)
        ax.text(x, Y_MAIN + h / 2 + 0.15, f"1/{2 ** (i + 1)}\n{size}", ha="center", va="bottom", fontsize=13, color=MUTED)
        draw_arrow(ax, (prev, Y_MAIN), (x - 0.475, Y_MAIN))
        prev = x + 0.475
    draw_box(ax, 8.6, Y_MAIN, 1.1, 1.4, "fc6, fc7\nconv\n4096 ch", HEAD)
    draw_box(ax, 10.0, Y_MAIN, 1.0, 1.4, "score\n1×1\n19 ch", HEAD)
    draw_arrow(ax, (prev, Y_MAIN), (8.05, Y_MAIN))
    draw_arrow(ax, (9.15, Y_MAIN), (9.5, Y_MAIN))
    ax.text(9.3, Y_MAIN + 0.85, "1/32\n16×32", ha="center", va="bottom", fontsize=13, color=MUTED)
    prev = 10.5

    if model in ("fcn16s", "fcn8s"):  # skip da pool4, a stride 16
        draw_box(ax, 11.2, Y_MAIN, 0.75, 1.0, "up\n×2", UP)
        draw_arrow(ax, (prev, Y_MAIN), (10.825, Y_MAIN))
        draw_arrow(ax, (11.575, Y_MAIN), (12.0, Y_MAIN))
        draw_box(ax, 9.3, Y_SKIP4, 2.4, 0.8, "score pool4\n1×1, 19 ch", SKIP4)
        draw_arrow(ax, (5.9, Y_MAIN - 0.9), (5.9, Y_SKIP4), (8.1, Y_SKIP4))
        draw_arrow(ax, (10.5, Y_SKIP4), (12.25, Y_SKIP4), (12.25, Y_MAIN - 0.25))
        ax.text(12.25, Y_MAIN + 0.4, "1/16\n32×64", ha="center", va="bottom", fontsize=13, color=MUTED)
        draw_sum(ax, 12.25)
        prev = 12.5
    if model == "fcn8s":  # skip da pool3, a stride 8
        draw_box(ax, 13.1, Y_MAIN, 0.75, 1.0, "up\n×2", UP)
        draw_arrow(ax, (prev, Y_MAIN), (12.725, Y_MAIN))
        draw_arrow(ax, (13.475, Y_MAIN), (13.85, Y_MAIN))
        draw_box(ax, 9.3, Y_SKIP3, 2.4, 0.8, "score pool3\n1×1, 19 ch", SKIP3)
        draw_arrow(ax, (4.6, Y_MAIN - 1.1), (4.6, Y_SKIP3), (8.1, Y_SKIP3))
        draw_arrow(ax, (10.5, Y_SKIP3), (14.1, Y_SKIP3), (14.1, Y_MAIN - 0.25))
        ax.text(14.1, Y_MAIN + 0.4, "1/8\n64×128", ha="center", va="bottom", fontsize=13, color=MUTED)
        draw_sum(ax, 14.1)
        prev = 14.35

    factor = {"fcn32s": 32, "fcn16s": 16, "fcn8s": 8}[model]
    draw_box(ax, 15.2, Y_MAIN, 0.95, 1.6, f"up\n×{factor}\nfisso", UP)
    draw_arrow(ax, (prev, Y_MAIN), (14.725, Y_MAIN))
    draw_box(ax, 16.9, Y_MAIN, 1.2, 3.4, "maschera\n512×1024\n19 classi", "white")
    draw_arrow(ax, (15.675, Y_MAIN), (16.3, Y_MAIN))
    ax.set(xlim=(-0.1, 17.7), ylim=(0.1, 7.5), aspect="equal")
    ax.axis("off")
    save(fig, f"arch_{model}.png")


# ------------------------------------------------------------------ ingrandimenti
@torch.no_grad()
def predict(run_name: str, img: torch.Tensor) -> np.ndarray:
    """Predizione su CPU con i pesi di best.pth."""
    model_name, run_dir = RUNS[run_name]
    model = MODELS[model_name](pretrained=False)
    model.load_state_dict(torch.load(run_dir / "best.pth", map_location="cpu", weights_only=True))
    return model.eval()(img[None]).argmax(dim=1)[0].numpy()


def plot_panels(panels: dict[str, np.ndarray], file_name: str, n_cols: int) -> None:
    n_rows = -(-len(panels) // n_cols)
    h, w = next(iter(panels.values())).shape[:2]
    width = 5.2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(width * n_cols, (width * h / w + 0.5) * n_rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, panel) in zip(axes.flat, panels.items()):
        ax.imshow(panel, interpolation="nearest")
        ax.set_title(title, fontsize=17)
    fig.tight_layout()
    save(fig, file_name)


def plot_zooms() -> None:
    """Stessa scena e stesso ritaglio per tutte le reti."""
    _, _, test = split_train_val_test()
    with ProcessPoolExecutor() as pool:  # stessa scelta di figures.pick_test_images, in parallelo
        counts = np.array(list(pool.map(count_cityscapes, test[1], chunksize=16)))
    index = int(np.argsort(counts[:, THIN_CLASSES].sum(axis=1))[::-1][SCENE_RANK])
    print("Scena scelta:", test[0][index].name)

    img, mask = CityscapeDataset(*test, get_val_transforms(conf.IMAGENET_MEAN, conf.IMAGENET_STD))[index]
    mask = mask.numpy()
    image = np.clip(img.permute(1, 2, 0).numpy() * conf.IMAGENET_STD + conf.IMAGENET_MEAN, 0, 1)
    preds = {name: decode_segmap(predict(name, img)) for name in ZOOM_RUNS.values()}
    truth = decode_segmap(mask)
    box = zoom_box(mask)

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
    for ax, panel, title in zip(axes, (image, truth), ("Immagine", "Ground truth")):
        ax.imshow(panel)
        ax.add_patch(Rectangle((box[1].start, box[0].start), box[1].stop - box[1].start, box[0].stop - box[0].start,
                               fill=False, edgecolor="white", linewidth=3))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    save(fig, "scene.png")

    # Contrasto allargato solo per la figura: l'originale è molto scura
    low, high = np.percentile(image[box], (1, 99))
    crop = np.clip((image[box] - low) / (high - low), 0, 1) ** 0.8
    base = {"Immagine": crop, "Ground truth": truth[box]}
    for tag, name in ZOOM_RUNS.items():
        plot_panels({**base, name: preds[name][box]}, f"zoom_{tag}.png", n_cols=3)
    plot_panels({**base, **{name: p[box] for name, p in preds.items()}}, "zoom_all.png", n_cols=3)


# ------------------------------------------------------------------ grafici dei risultati
def plot_iou_pair(metrics: dict[str, dict], before: str, after: str, file_name: str, note: str = "") -> None:
    """IoU di test per classe di due run, con la differenza scritta sopra le barre.

    note: aggiunta al nome della seconda run nella legenda (es. " (ImageNet)").
    """
    iou = [scores_per_class(metrics[name], "iou") for name in (before, after)]
    x = np.arange(conf.N_CLASSES)
    fig, ax = plt.subplots(figsize=(15, 5.5))
    for name, extra, values, offset in zip((before, after), ("", note), iou, (-0.2, 0.2)):
        ax.bar(x + offset, values, 0.37, color=COLORS[name], label=f"{name}{extra}: mIoU {metrics[name]['miou']:.3f}")
    for i, (a, b) in enumerate(zip(*iou)):
        ax.text(i, max(a, b) + 0.015, f"{round(b - a, 2) + 0.0:+.2f}", ha="center", fontsize=12)
    ax.set_xticks(x, conf.CLASS_NAMES, rotation=40, ha="right")
    ax.set(ylabel="IoU di test", ylim=(0, 1.05))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    save(fig, file_name)


def plot_dice_pred_gt(metrics: dict[str, dict]) -> None:
    """Pixel predetti / pixel veri delle classi sottili, FCN-16s con e senza Dice (test)."""
    x = np.arange(len(THIN_CLASSES))
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for name, label, offset in (("FCN-16s", "FCN-16s, solo CE", -0.2), ("FCN-16s + Dice", "FCN-16s, CE + Dice", 0.2)):
        cm = np.array(metrics[name]["confusion_matrix"], dtype=float)  # cm[vera][predetta]
        ratio = (cm.sum(axis=0) / cm.sum(axis=1))[THIN_CLASSES]
        ax.bar(x + offset, ratio, 0.37, color=COLORS[name], label=label)
        for xi, r in zip(x + offset, ratio):
            ax.text(xi, r / 2, f"{r:.2f}", ha="center", va="center")  # a metà barra, lontano dalla linea a 1
    ax.axhline(1.0, color=INK, linewidth=1.2, linestyle="--")  # 1 = predetta tanto quanto c'è davvero
    ax.set_xticks(x, [conf.CLASS_NAMES[c] for c in THIN_CLASSES])
    ax.set(ylabel="pixel predetti / pixel veri (test)", ylim=(0, 1.2))
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    save(fig, "dice_pred_gt.png")


def plot_dice_weight() -> None:
    """mIoU di validazione dopo 5 epoche per ogni peso del Dice (peso scelto evidenziato)."""
    results = sorted(json.loads(DICE_WEIGHT_RESULTS.read_text()), key=lambda r: r["dice_weight"])
    miou = [r["miou"] for r in results]
    x = range(len(results))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(x, miou, color=MUTED, linewidth=2)
    best = int(np.argmax(miou))
    for i, m in enumerate(miou):
        ax.plot(i, m, "o", markersize=13, color=COLORS["FCN-16s + Dice"] if i == best else MUTED)
        # Etichetta dal lato libero dalla linea: sotto a destra prima del massimo, sopra a destra dopo
        shift, align = ((0, 12), "center") if i == best else ((8, -20), "left") if i < best else ((6, 10), "left")
        ax.annotate(f"{m:.3f}", (i, m), xytext=shift, textcoords="offset points", ha=align,
                    fontweight="bold" if i == best else "normal")
    ax.set_xticks(x, [f"{r['dice_weight']:g}" for r in results])
    ax.set(xlabel="peso del Dice (0 = solo CE)", ylabel="mIoU di validazione", ylim=(0.51, 0.55), xlim=(-0.4, len(x) - 0.6))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    save(fig, "dice_weight.png")


def plot_miou_summary(metrics: dict[str, dict]) -> None:
    """mIoU di test delle quattro tappe, con il guadagno di ogni passo."""
    names = list(ZOOM_RUNS.values())
    miou = [metrics[name]["miou"] for name in names]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(range(len(names)), miou, 0.78, color=[COLORS[name] for name in names])
    for i, m in enumerate(miou):
        ax.text(i, m + 0.012, f"{m:.3f}", ha="center", fontsize=20, fontweight="bold")
    for i, step in enumerate(("+ skip pool4", "+ Dice loss", "+ skip pool3")):
        ax.text(i + 1, miou[i + 1] / 2, f"{step}\n{miou[i + 1] - miou[i]:+.3f}", ha="center", va="center", fontsize=14)
    ax.set_xticks(range(len(names)), names)
    ax.set(ylabel="mIoU di test", ylim=(0, 0.75))
    ax.tick_params(axis="x", length=0)
    save(fig, "miou_summary.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for model in ("fcn32s", "fcn16s", "fcn8s"):
        plot_architecture(model)

    metrics = load_test_metrics()
    plot_iou_pair(metrics, "FCN-32s da zero", "FCN-32s", "iou_scratch_vs_imagenet.png", note=" (ImageNet)")
    plot_iou_pair(metrics, "FCN-32s", "FCN-16s", "iou_32s_vs_16s.png")
    plot_iou_pair(metrics, "FCN-16s + Dice", "FCN-8s + Dice", "iou_16s_vs_8s.png")  # stessa loss: isola lo skip
    plot_dice_pred_gt(metrics)
    plot_dice_weight()
    plot_miou_summary(metrics)

    train, _, _ = split_train_val_test()
    _, camvid_masks = collect_split(camvid_conf.DATA_ROOT / "train", camvid_conf.DATA_ROOT / "train_labels")
    with ProcessPoolExecutor() as pool:
        cityscapes = sum(pool.map(count_cityscapes, train[1], chunksize=16))
        camvid = sum(pool.map(count_camvid, camvid_masks, chunksize=16))
    plot_class_freq(cityscapes[:conf.N_CLASSES], conf.CLASS_NAMES, "class_freq_cityscapes.png")
    plot_class_freq(camvid[:camvid_conf.N_CLASSES], camvid_conf.CLASS_NAMES, "class_freq_camvid.png")

    plot_zooms()
    print(f"Figure salvate in {OUT_DIR}")


if __name__ == "__main__":
    main()
