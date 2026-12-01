"""Figure del punto 3 per la relazione (stesse di figures.py del punto 1, più il guadagno per classe).

Run confrontate (RUNS): variante 1 zero-shot, variante 2 ImageNet, variante 3 Cityscapes, variante 3b
Cityscapes con conv1-conv5 congelati. Una run la cui
cartella non esiste ancora (es. la variante 3) viene saltata: basta rilanciare lo script a run finita.

Uso: python camvid_figures.py   (risultati in outputs/figures_es3/, le figure del punto 1 non si toccano)

Produce:
  iou_gain_<a>_vs_<b>.png  IoU di test per classe di due run e differenza b - a (sotto)
  val_miou.png             mIoU di validazione per epoca delle run addestrate (lo zero-shot non ha epoche)
  loss_curves.png          loss di train (tratteggiata) e di validazione (continua) per epoca, stesse run
  ce_dice_curves.png       CE e Dice separate per epoca (solo le run che le hanno nel log: dalla 3b in poi)
  iou_per_class.png        IoU di test per classe, run affiancate
  f1_per_class.png         F1 di test per classe, run affiancate
  recall_pred_gt.png       per classe: recall e pixel predetti / pixel veri (sotto 1 = sotto-predetta)
  confusion_<run>.png      confusion matrix di test normalizzata per riga (diagonale = recall)
  qualitative.png          immagine | ground truth | predizione di ogni run, su immagini di test
  qualitative_zoom.png     come sopra, ritagliato sulla zona con più pali/cartelli/pedoni/ciclisti
  inference.json           parametri e tempo di inferenza per immagine (720x960, batch 1, AMP)
"""
import csv
import json
import time

import matplotlib

matplotlib.use("Agg")  # salva i grafici su file senza aprire finestre
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

import camvid_conf as conf
from camvid_dataset import build_split
from camvid_engine import create_model, load_cityscapes_model
from camvid_utils import cityscapes_to_camvid_index, decode_segmap, to_camvid_soft

# ------------------------------------------------------------------ parametri
OUT_DIR = conf.OUTPUT_DIR / "figures_es3"

# Nome in figura -> (pesi di partenza, cartella della run, etichetta nei nomi dei file).
# "zero-shot" = rete di Cityscapes non riaddestrata (in figura "Senza fine-tuning": "zero-shot" in senso stretto
# indica classi mai viste, qui cambia solo il dominio); le varianti 3 e 3b hanno lo stesso init ma etichette diverse
RUNS = {
    "Senza fine-tuning (Cityscapes)": ("zero-shot", conf.OUTPUT_DIR / "es3_zero_shot", "zero_shot"),
    "Fine-tuning da ImageNet": ("imagenet", conf.OUTPUT_DIR / f"es3_{conf.MODEL}_{conf.LOSS}_imagenet", "imagenet"),
    "Fine-tuning da Cityscapes": ("cityscapes", conf.OUTPUT_DIR / f"es3_{conf.MODEL}_{conf.LOSS}_cityscapes",
                                  "cityscapes"),
    "Fine-tuning da Cityscapes, conv congelati": (
        "cityscapes", conf.OUTPUT_DIR / f"es3_{conf.MODEL}_{conf.LOSS}_cityscapes_freeze_conv", "cityscapes_freeze_conv"),
}
# Un colore fisso per run, nell'ordine di RUNS (una run che manca non fa cambiare colore alle altre):
# grigio per lo zero-shot (riferimento senza training), poi blu e arancio come nel punto 1, viola per la 3b
RUN_COLORS = ["#8c8c8c", "#2a78d6", "#eb6834", "#7b4fc9"]
# Coppie (prima, dopo) per i grafici del guadagno per classe
GAIN_PAIRS = [("Senza fine-tuning (Cityscapes)", "Fine-tuning da ImageNet"),
              ("Fine-tuning da ImageNet", "Fine-tuning da Cityscapes"),
              ("Fine-tuning da Cityscapes", "Fine-tuning da Cityscapes, conv congelati")]
GAIN_COLORS = ("#1baf7a", "#d64545")  # differenza positiva / negativa

N_QUALITATIVE = 4
SMALL_CLASSES = [conf.CLASS_NAMES.index(c) for c in ["Pole", "SignSymbol", "Pedestrian", "Bicyclist"]]
ZOOM_SIZE = (240, 320)         # ritaglio delle figure zoom (sull'immagine 720x960, stesso rapporto 3:4)

TIMING_WARMUP, TIMING_STEPS = 10, 50


def available_runs() -> dict[str, tuple[str, object, str]]:
    """Run con test_metrics.json già presente, con il loro colore fisso."""
    runs = {}
    for (name, (init, run_dir, _)), color in zip(RUNS.items(), RUN_COLORS):
        if (run_dir / "test_metrics.json").exists():
            runs[name] = (init, run_dir, color)
        else:
            print(f"Salto {name}: manca {run_dir / 'test_metrics.json'}")
    return runs


def file_tag(name: str) -> str:
    """Nome della run -> pezzo di nome di file: "Fine-tuning da ImageNet" -> "imagenet"."""
    return RUNS[name][2]


# ------------------------------------------------------------------ metriche dalla confusion matrix
def class_scores(m: dict) -> dict[str, np.ndarray]:
    """IoU, F1, recall e pixel predetti / veri per classe dalla confusion matrix (cm[vera][predetta])."""
    cm = np.array(m["confusion_matrix"], dtype=float)
    tp, gt, pred = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)  # gt = TP + FN, pred = TP + FP
    return {"iou": tp / (gt + pred - tp), "f1": 2 * tp / (gt + pred), "recall": tp / gt, "pred_gt": pred / gt}


def style_axis(ax) -> None:
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ------------------------------------------------------------------ grafici dai file delle run
def plot_iou_gain(metrics: dict[str, dict], runs: dict, before: str, after: str) -> None:
    """Sopra: IoU per classe delle due run; sotto: differenza after - before (verde = migliora)."""
    iou_a, iou_b = class_scores(metrics[before])["iou"], class_scores(metrics[after])["iou"]
    diff = iou_b - iou_a
    x = np.arange(conf.N_CLASSES)
    fig, (ax_iou, ax_diff) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, height_ratios=[3, 2])
    for i, (name, iou) in enumerate([(before, iou_a), (after, iou_b)]):
        ax_iou.bar(x + (i - 0.5) * 0.4, iou, 0.37, color=runs[name][2],
                   label=f"{name} (mIoU {metrics[name]['miou']:.3f})")
    ax_iou.set(ylabel="IoU di test", ylim=(0, 1.15), title=f"IoU per classe sul test di CamVid: {before} -> {after}")
    ax_iou.legend(ncol=2, loc="upper center", frameon=False)

    ax_diff.bar(x, diff, 0.6, color=[GAIN_COLORS[0] if d >= 0 else GAIN_COLORS[1] for d in diff])
    for xi, d in zip(x, diff):  # valore sopra (o sotto) ogni barra
        ax_diff.text(xi, d + (0.01 if d >= 0 else -0.01), f"{d:+.2f}", ha="center",
                     va="bottom" if d >= 0 else "top", fontsize=9)
    ax_diff.axhline(0, color="black", linewidth=1)
    mean_diff = metrics[after]["miou"] - metrics[before]["miou"]
    ax_diff.set(ylabel="differenza di IoU", title=f"Differenza per classe (mIoU {mean_diff:+.3f})")
    low, high = min(diff.min(), 0), max(diff.max(), 0)
    ax_diff.set_ylim(low - 0.08, high + 0.08)  # spazio per le etichette
    ax_diff.set_xticks(x, conf.CLASS_NAMES)
    for ax in (ax_iou, ax_diff):
        style_axis(ax)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"iou_gain_{file_tag(before)}_vs_{file_tag(after)}.png", dpi=150)
    plt.close(fig)


def plot_val_miou(runs: dict) -> None:
    """mIoU di validazione per epoca, una linea per run addestrata (da log.csv)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, (_, run_dir, color) in runs.items():
        if not (run_dir / "log.csv").exists():  # zero-shot: nessun training
            continue
        with open(run_dir / "log.csv", newline="") as f:
            log = list(csv.DictReader(f))
        epochs = [int(row["epoch"]) for row in log]
        mious = [float(row["val_miou"]) for row in log]
        ax.plot(epochs, mious, color=color, linewidth=2, label=name)
        best = int(np.argmax(mious))
        ax.plot(epochs[best], mious[best], "o", color=color, markersize=8)
    ax.set(xlabel="epoca", ylabel="mIoU di validazione", title="CamVid: mIoU di validazione (pallino = best.pth)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "val_miou.png", dpi=150)
    plt.close(fig)


def plot_loss_curves(runs: dict) -> None:
    """Train loss (tratteggiata) e val loss (continua) per epoca, un colore per run addestrata (da log.csv)."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, (_, run_dir, color) in runs.items():
        if not (run_dir / "log.csv").exists():  # zero-shot: nessun training
            continue
        with open(run_dir / "log.csv", newline="") as f:
            log = list(csv.DictReader(f))
        epochs = [int(row["epoch"]) for row in log]
        train_loss = [float(row["train_loss"]) for row in log]
        val_loss = [float(row["val_loss"]) for row in log]
        ax.plot(epochs, train_loss, "--", color=color, linewidth=1.5, label=f"{name}: train")
        ax.plot(epochs, val_loss, "-", color=color, linewidth=2, label=f"{name}: val")
        # Pallino sulla val loss all'epoca di best.pth (miglior mIoU di val, non minima val loss)
        best = int(np.argmax([float(row["val_miou"]) for row in log]))
        ax.plot(epochs[best], val_loss[best], "o", color=color, markersize=8)
    ax.set(xlabel="epoca", ylabel=f"loss ({conf.LOSS})",
           title="CamVid: loss di train (tratteggiata) e di validazione (continua); pallino = best.pth")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "loss_curves.png", dpi=150)
    plt.close(fig)


def plot_ce_dice_curves(runs: dict) -> None:
    """CE (sinistra) e Dice (destra) per epoca, train tratteggiata e val continua. Solo le run che le hanno
    nel log.csv (colonne train_ce, train_dice, val_ce, val_dice: dalla variante 3b in poi)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True)
    plotted = False
    for name, (_, run_dir, color) in runs.items():
        if not (run_dir / "log.csv").exists():
            continue
        with open(run_dir / "log.csv", newline="") as f:
            log = list(csv.DictReader(f))
        if "val_ce" not in log[0]:  # run vecchia: solo la loss totale
            continue
        epochs = [int(row["epoch"]) for row in log]
        for ax, part in zip(axes, ("ce", "dice")):
            ax.plot(epochs, [float(row[f"train_{part}"]) for row in log], "--", color=color, linewidth=1.5,
                    label=f"{name}: train")
            ax.plot(epochs, [float(row[f"val_{part}"]) for row in log], "-", color=color, linewidth=2,
                    label=f"{name}: val")
        plotted = True
    if not plotted:
        print("Nessuna run con CE e Dice separate nel log: salto ce_dice_curves.png")
        plt.close(fig)
        return
    axes[0].set(xlabel="epoca", ylabel="cross-entropy", title="Cross-entropy")
    axes[1].set(xlabel="epoca", ylabel="Dice loss (1 - Dice medio)", title="Dice loss")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.suptitle("CamVid: componenti della loss CE + Dice (tratteggiata = train, continua = validazione)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ce_dice_curves.png", dpi=150)
    plt.close(fig)


def plot_per_class(metrics: dict[str, dict], runs: dict, score: str) -> None:
    """Barre affiancate di IoU ("iou") o F1 ("f1") di test per classe, una barra per run."""
    label = {"iou": "IoU", "f1": "F1"}[score]
    n_runs = len(metrics)
    width = 0.8 / n_runs
    x = np.arange(conf.N_CLASSES)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for i, (name, m) in enumerate(metrics.items()):
        values = class_scores(m)[score]
        ax.bar(x + (i - (n_runs - 1) / 2) * width, values, width * 0.9, color=runs[name][2],
               label=f"{name} (m{label} {np.nanmean(values):.3f})")
    ax.set_xticks(x, conf.CLASS_NAMES)
    ax.set(ylabel=f"{label} di test", ylim=(0, 1.15), title=f"{label} per classe sul test di CamVid")
    style_axis(ax)
    ax.legend(ncol=n_runs, loc="upper center", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{score}_per_class.png", dpi=150)
    plt.close(fig)


def plot_recall_pred_gt(metrics: dict[str, dict], runs: dict) -> None:
    """Per classe, una barra per run: recall (sopra) e pixel predetti / pixel veri (sotto)."""
    n_runs = len(metrics)
    width = 0.8 / n_runs
    x = np.arange(conf.N_CLASSES)
    fig, (ax_rec, ax_ratio) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
    for i, (name, m) in enumerate(metrics.items()):
        s = class_scores(m)
        offset = (i - (n_runs - 1) / 2) * width
        ax_rec.bar(x + offset, s["recall"], width * 0.9, color=runs[name][2], label=name)
        ax_ratio.bar(x + offset, s["pred_gt"], width * 0.9, color=runs[name][2], label=name)
    ax_rec.set(ylabel="recall di test", ylim=(0, 1.2), title="Recall e pixel predetti / pixel veri per classe (test)")
    ax_ratio.axhline(1.0, color="black", linewidth=1)  # 1 = la classe è predetta tanto quanto c'è
    ax_ratio.set(ylabel="pixel predetti / pixel veri")
    ax_ratio.set_xticks(x, conf.CLASS_NAMES)
    for ax in (ax_rec, ax_ratio):
        style_axis(ax)
    ax_rec.legend(ncol=n_runs, loc="upper center", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "recall_pred_gt.png", dpi=150)
    plt.close(fig)


def plot_confusion(name: str, m: dict) -> None:
    """Confusion matrix normalizzata per riga: riga = classe vera, colonna = classe predetta."""
    cm = np.array(m["confusion_matrix"], dtype=float)
    cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cmap = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#86b6ef", "#256abf", "#0d366b"])
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=1)
    for t in range(conf.N_CLASSES):
        for p in range(conf.N_CLASSES):
            if cm[t, p] >= 0.05:  # solo i valori rilevanti, per leggibilità
                ax.text(p, t, f"{cm[t, p]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[t, p] > 0.5 else "black")
    ax.set_xticks(range(conf.N_CLASSES), conf.CLASS_NAMES, rotation=90)
    ax.set_yticks(range(conf.N_CLASSES), conf.CLASS_NAMES)
    ax.set(xlabel="classe predetta", ylabel="classe vera", title=f"{name} (test, mIoU {m['miou']:.3f})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"confusion_{file_tag(name)}.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ modelli
def load_run_model(init: str, run_dir) -> torch.nn.Module:
    """Rete della run in eval su GPU: zero-shot = rete di Cityscapes (19 uscite), altrimenti best.pth (11)."""
    if init == "zero-shot":
        model = load_cityscapes_model()
    else:
        model = create_model("imagenet")  # struttura a 11 classi; i pesi sono poi tutti sovrascritti
        model.load_state_dict(torch.load(run_dir / "best.pth", map_location="cpu", weights_only=True))
    return model.cuda().eval()


@torch.no_grad()
def predict(model: torch.nn.Module, img: torch.Tensor, mapping: torch.Tensor | None) -> np.ndarray:
    """Classi CamVid predette; con mapping (zero-shot) le 19 classi Cityscapes si convertono in modo soft."""
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(img[None].cuda())
    pred = to_camvid_soft(logits, mapping) if mapping is not None else logits.argmax(dim=1)
    return pred[0].cpu().numpy()


@torch.no_grad()
def measure_inference(model: torch.nn.Module) -> float:
    """Millisecondi per immagine 720x960 (batch 1, AMP), dopo qualche passo di riscaldamento."""
    x = torch.randn(1, 3, conf.IMG_HEIGHT, conf.IMG_WIDTH, device="cuda")
    for step in range(TIMING_WARMUP + TIMING_STEPS):
        if step == TIMING_WARMUP:
            torch.cuda.synchronize()  # la GPU lavora in modo asincrono: si aspetta che finisca
            start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            model(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / TIMING_STEPS * 1000


# ------------------------------------------------------------------ figure qualitative
def pick_test_images(ds) -> list[int]:
    """Indici delle immagini di test con più pixel delle classi piccole (pali, cartelli, pedoni, ciclisti)."""
    counts = [np.isin(ds[i][1].numpy(), SMALL_CLASSES).sum() for i in range(len(ds))]
    return [int(i) for i in np.argsort(counts)[::-1][:N_QUALITATIVE]]


def zoom_box(mask: np.ndarray) -> tuple[slice, slice]:
    """Ritaglio ZOOM_SIZE centrato sui pixel delle classi piccole (dentro i bordi dell'immagine)."""
    ys, xs = np.nonzero(np.isin(mask, SMALL_CLASSES))
    h, w = ZOOM_SIZE
    top = int(np.clip(np.median(ys) - h // 2, 0, mask.shape[0] - h))
    left = int(np.clip(np.median(xs) - w // 2, 0, mask.shape[1] - w))
    return slice(top, top + h), slice(left, left + w)


def plot_qualitative(rows: list[dict], names: list[str], zoom: bool) -> None:
    """Una riga per immagine: immagine | ground truth | una colonna per run."""
    cols = ["immagine", "ground truth"] + names
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(3.4 * len(cols), 2.7 * len(rows)))
    for r, row in enumerate(rows):
        box = zoom_box(row["mask"]) if zoom else (slice(None), slice(None))
        panels = [row["image"], decode_segmap(row["mask"])] + [decode_segmap(p) for p in row["preds"]]
        for c, panel in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(panel[box])
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=10)
    fig.suptitle("Predizioni sul test di CamVid" + (" (ingrandimento su pali, cartelli, pedoni, ciclisti)" if zoom
                                                    else "") + "; nero = pixel ignorati (Void)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / ("qualitative_zoom.png" if zoom else "qualitative.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = available_runs()

    # 1. Grafici dai file già salvati (log.csv, test_metrics.json): niente GPU
    metrics = {name: json.loads((run_dir / "test_metrics.json").read_text()) for name, (_, run_dir, _) in runs.items()}
    for before, after in GAIN_PAIRS:
        if before in metrics and after in metrics:
            plot_iou_gain(metrics, runs, before, after)
    plot_val_miou(runs)
    plot_loss_curves(runs)
    plot_ce_dice_curves(runs)
    plot_per_class(metrics, runs, "iou")
    plot_per_class(metrics, runs, "f1")
    plot_recall_pred_gt(metrics, runs)
    for name, m in metrics.items():
        plot_confusion(name, m)

    # 2. Immagini di test per le figure qualitative (stesse per tutte le run)
    ds = build_split("test", batch_size=1).dataset
    idx = pick_test_images(ds)
    print("Immagini di test scelte:", [ds.images[i].name for i in idx])
    mean, std = np.array(conf.IMAGENET_MEAN), np.array(conf.IMAGENET_STD)
    rows = []
    for i in idx:
        img, mask = ds[i]
        image = np.clip(img.permute(1, 2, 0).numpy() * std + mean, 0, 1)  # denormalizzata per mostrarla
        rows.append({"img": img, "image": image, "mask": mask.numpy(), "preds": []})

    # 3. Una run alla volta (in 4 GB non stanno due reti insieme): predizioni e tempo di inferenza
    mapping = cityscapes_to_camvid_index(conf.CITYSCAPES_CLASS_NAMES)
    inference = {}
    for name, (init, run_dir, _) in runs.items():
        model = load_run_model(init, run_dir)
        for row in rows:
            row["preds"].append(predict(model, row["img"], mapping if init == "zero-shot" else None))
        ms = measure_inference(model)
        inference[name] = {"params_total": sum(p.numel() for p in model.parameters()),
                           "ms_per_image": ms, "images_per_s": 1000 / ms}
        print(f"{name}: {ms:.1f} ms per immagine ({1000 / ms:.1f} img/s)")
        del model
        torch.cuda.empty_cache()
    (OUT_DIR / "inference.json").write_text(json.dumps(inference, indent=2))

    plot_qualitative(rows, list(runs), zoom=False)
    plot_qualitative(rows, list(runs), zoom=True)
    print(f"Figure salvate in {OUT_DIR}")


if __name__ == "__main__":
    main()
