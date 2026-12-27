"""Esempi di confronto e analisi degli errori per le slide del punto 1 (completa slide_figures.py).

Uso: python slide_errors.py   (risultati in outputs/figures_slides/)
La prima volta analizza tutto il test con le quattro reti (GPU, circa 2 minuti) e salva error_analysis.json;
poi riusa quel file e bastano pochi secondi su CPU. Per rifare l'analisi si cancella il json.

Produce:
  iou_fcn32s.png                 IoU di test per classe della sola FCN-32s
  compare_32s_16s_a.png, _b.png  immagine | ground truth | 32s | 16s
  ce_pred_gt.png                 16s con sola CE: pixel predetti / veri, classi dalla più frequente alla più rara
  ce_missed.png                  16s con sola CE: pixel di pali, semafori e cartelli mancati (in rosso)
  compare_ce_dice.png            stesse scene: ground truth | CE | CE + Dice
  iou_ce_vs_dice.png             IoU per classe della 16s con CE e con CE + Dice
  errors_border_interior.png     tasso di errore vicino ai bordi e all'interno degli oggetti, per rete
  broken_objects.png             veicoli grandi predetti solo in parte (8s)
  unresolved.png                 esempi di errori della 8s: camion, tram, muro
"""
import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch

import conf
from dataset import CityscapeDataset, split_train_val_test
from engine import MODELS
from figures import RUNS, load_test_metrics, scores_per_class
from slide_figures import COLORS, INK, OUT_DIR, THIN_CLASSES, plot_iou_pair, save
from transforms import get_val_transforms
from utils import decode_segmap

# ------------------------------------------------------------------ parametri
NETS = ["FCN-32s", "FCN-16s", "FCN-16s + Dice", "FCN-8s + Dice"]
ANALYSIS_FILE = OUT_DIR / "error_analysis.json"
BORDER = 5                       # "bordo" = entro 5 pixel dal confine tra due classi (immagine 512x1024)
VEHICLES = ["car", "truck", "bus", "train"]
MIN_OBJECT = 1500                # pixel minimi di un oggetto (regione connessa) nell'analisi dei veicoli
BROKEN = (0.2, 0.8)              # "spezzato": quota di pixel giusti compresa in questo intervallo

# Scene scelte a mano fra quelle in cui l'effetto è più grande: illustrano, non misurano.
# nome dell'immagine -> angolo (riga, colonna) del ritaglio; None = immagine intera
CROP = (256, 512)
SKIP_A = {"munster_000159_000019": (10, 512), "frankfurt_000001_010444": (50, 256)}
SKIP_B = {"frankfurt_000001_021406": (80, 300), "frankfurt_000001_007973": (60, 40)}
CE_DICE = {"frankfurt_000001_014741": (50, 512), "frankfurt_000001_062793": (60, 0)}
UNRESOLVED = {21: None, 91: None, 312: None}  # indici nel test: camion, tram, muro


# ------------------------------------------------------------------ analisi su tutto il test
def load_net(name: str) -> torch.nn.Module:
    model_name, run_dir = RUNS[name]
    model = MODELS[model_name](pretrained=False)
    model.load_state_dict(torch.load(run_dir / "best.pth", map_location="cpu", weights_only=True))
    return model.eval()


def border_mask(mask: np.ndarray) -> np.ndarray:
    """True nei pixel che hanno un'altra classe entro BORDER pixel."""
    kernel = np.ones((2 * BORDER + 1, 2 * BORDER + 1), np.uint8)
    return cv2.dilate(mask, kernel) != cv2.erode(mask, kernel)


@torch.inference_mode()
def analyze_test(ds: CityscapeDataset) -> dict:
    """Errori ai bordi e all'interno per ogni rete; veicoli spezzati e pixel interni per classe per la 8s."""
    nets = [load_net(name).half().cuda() for name in NETS]
    errors, pixels = np.zeros((len(NETS), 2)), np.zeros(2)        # colonne: bordo, interno
    class_errors = np.zeros((conf.N_CLASSES, 2))                  # solo 8s
    objects = {name: [0, 0] for name in VEHICLES}                 # [oggetti, spezzati], solo 8s
    for img, mask in torch.utils.data.DataLoader(ds, batch_size=None, num_workers=6):
        mask = mask.numpy().astype(np.uint8)
        valid, border = mask != conf.IGNORE_INDEX, border_mask(mask)
        zones = (valid & border, valid & ~border)
        pixels += [z.sum() for z in zones]
        for k, net in enumerate(nets):
            pred = net(img[None].cuda().half()).argmax(dim=1)[0].byte().cpu().numpy()
            errors[k] += [((pred != mask) & z).sum() for z in zones]
        for c in range(conf.N_CLASSES):  # pred è quella dell'ultima rete, la 8s
            class_errors[c] += [((pred != c) & (mask == c) & z).sum() for z in zones]
        for name in VEHICLES:
            c = conf.CLASS_NAMES.index(name)
            n, labels, stats, _ = cv2.connectedComponentsWithStats((mask == c).astype(np.uint8))
            for j in range(1, n):
                if stats[j, cv2.CC_STAT_AREA] >= MIN_OBJECT:
                    right = (pred[labels == j] == c).mean()
                    objects[name][0] += 1
                    objects[name][1] += int(BROKEN[0] < right < BROKEN[1])
    interior_share = class_errors[:, 1] / class_errors.sum(axis=1)
    return {"error_rate": {n: {"border": e[0] / pixels[0], "interior": e[1] / pixels[1]} for n, e in zip(NETS, errors)},
            "border_share_8s": errors[-1, 0] / errors[-1].sum(), "border_pixels": pixels[0] / pixels.sum(),
            "interior_error_share_8s": dict(zip(conf.CLASS_NAMES, interior_share)), "objects_8s": objects}


# ------------------------------------------------------------------ grafici
def plot_iou_32s(m: dict) -> None:
    iou = scores_per_class(m, "iou")
    order = np.argsort(iou)  # barh disegna dal basso
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(range(len(order)), iou[order], color=COLORS["FCN-32s"], height=0.72)
    for y, i in enumerate(order):
        ax.text(iou[i] + 0.01, y, f"{iou[i]:.2f}", va="center", fontsize=13)
    ax.set_yticks(range(len(order)), [conf.CLASS_NAMES[i] for i in order])
    ax.set(xlabel="IoU di test", xlim=(0, 1.05))
    ax.tick_params(axis="y", length=0)
    save(fig, "iou_fcn32s.png")


def plot_ce_pred_gt(m: dict) -> None:
    """Pixel predetti / veri della 16s con sola CE. In rosso le classi disegnate meno dell'85% del dovuto."""
    cm = np.array(m["confusion_matrix"], dtype=float)  # cm[vera][predetta]
    gt = cm.sum(axis=1)
    ratio = cm.sum(axis=0) / gt
    order = np.argsort(gt)[::-1]
    fig, ax = plt.subplots(figsize=(13.5, 5))
    ax.bar(range(len(order)), ratio[order], 0.72, color=["#d64545" if ratio[i] < 0.85 else "#b5b5b5" for i in order])
    for x, i in enumerate(order):
        ax.text(x, ratio[i] / 2, f"{ratio[i]:.2f}", ha="center", va="center", fontsize=12)
    ax.axhline(1.0, color=INK, linewidth=1.2, linestyle="--")  # 1 = predetta tanto quanto c'è davvero
    ax.set_xticks(range(len(order)), [conf.CLASS_NAMES[i] for i in order], rotation=40, ha="right")
    ax.set(ylabel="pixel predetti / veri (test)", ylim=(0, 1.15), xlabel="dalla classe più frequente alla più rara")
    save(fig, "ce_pred_gt.png")


def plot_border_interior(rates: dict) -> None:
    """Due grafici separati: le due grandezze hanno scale molto diverse."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, zone, title in zip(axes, ("border", "interior"),
                               (f"Vicino ai bordi (entro {BORDER} pixel)", "All'interno degli oggetti")):
        values = [100 * rates[name][zone] for name in NETS]
        ax.bar(range(len(NETS)), values, 0.68, color=[COLORS[name] for name in NETS])
        for x, v in enumerate(values):
            ax.text(x, v + max(values) * 0.02, f"{v:.1f}%", ha="center", fontweight="bold")
        ax.set_xticks(range(len(NETS)), [name.replace(" + ", "\n+ ") for name in NETS])
        ax.set(title=title, ylim=(0, max(values) * 1.15), ylabel="pixel sbagliati (test)")
        ax.tick_params(axis="x", length=0)
    fig.tight_layout()
    save(fig, "errors_border_interior.png")


def plot_broken_objects(objects: dict) -> None:
    share = [100 * objects[name][1] / objects[name][0] for name in VEHICLES]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(range(len(share)), share, 0.62, color=["#b5b5b5"] + ["#d64545"] * 3)
    for x, (name, s) in enumerate(zip(VEHICLES, share)):
        ax.text(x, s + 1, f"{s:.0f}%", ha="center", fontweight="bold")
    ax.set_xticks(range(len(share)), [f"{name}\n({objects[name][1]} su {objects[name][0]})" for name in VEHICLES])
    ax.set(ylabel="oggetti riconosciuti\nsolo in parte (8s)", ylim=(0, max(share) * 1.2))
    ax.tick_params(axis="x", length=0)
    save(fig, "broken_objects.png")


# ------------------------------------------------------------------ esempi
def stretch(image: np.ndarray) -> np.ndarray:
    """Contrasto allargato, solo per la figura (le foto di Cityscapes sono scure)."""
    low, high = np.percentile(image, (1, 99))
    return np.clip((image - low) / (high - low), 0, 1) ** 0.8


def missed_overlay(image: np.ndarray, mask: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Foto in grigio con i pixel delle classi sottili: verde = trovati, rosso = mancati."""
    out = np.repeat(image.mean(axis=2, keepdims=True), 3, axis=2) * 0.6 + 0.25
    thin = np.isin(mask, THIN_CLASSES)
    out[thin & (pred == mask)] = (0.1, 0.69, 0.48)
    out[thin & (pred != mask)] = (0.9, 0.1, 0.1)
    return out


def plot_rows(rows: list[list[np.ndarray]], titles: list[str], file_name: str, legend: list | None = None) -> None:
    n_cols = len(titles)
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(5.2 * n_cols, 2.75 * len(rows)), squeeze=False)
    for r, panels in enumerate(rows):
        for c, panel in enumerate(panels):
            axes[r, c].imshow(panel, interpolation="nearest")
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=18)
    fig.tight_layout()
    if legend:
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.01), ncol=len(legend), frameon=False)
    save(fig, file_name)


@torch.inference_mode()
def plot_examples(ds: CityscapeDataset) -> None:
    names = [p.name.replace("_leftImg8bit.png", "") for p in ds.images]
    scenes = {names.index(n): corner for group in (SKIP_A, SKIP_B, CE_DICE) for n, corner in group.items()} | UNRESOLVED
    data = {}
    for i, corner in scenes.items():
        img, mask = ds[i]
        image = np.clip(img.permute(1, 2, 0).numpy() * conf.IMAGENET_STD + conf.IMAGENET_MEAN, 0, 1)
        box = (slice(None), slice(None)) if corner is None else tuple(slice(s, s + d) for s, d in zip(corner, CROP))
        data[i] = {"img": img, "box": box, "image": stretch(image[box]), "mask": mask.numpy()[box]}
    for name in NETS:  # una rete alla volta, su CPU
        net = load_net(name)
        for d in data.values():
            d[name] = net(d["img"][None]).argmax(dim=1)[0].numpy()[d["box"]]

    def pick(group: dict) -> list[dict]:
        return [data[names.index(n)] for n in group]

    for group, tag in ((SKIP_A, "a"), (SKIP_B, "b")):
        plot_rows([[d["image"], *(decode_segmap(d[k]) for k in ("mask", "FCN-32s", "FCN-16s"))] for d in pick(group)],
                  ["Immagine", "Ground truth", "FCN-32s", "FCN-16s"], f"compare_32s_16s_{tag}.png")
    plot_rows([[d["image"], decode_segmap(d["mask"]), decode_segmap(d["FCN-16s"]),
                missed_overlay(d["image"], d["mask"], d["FCN-16s"])] for d in pick(CE_DICE)],
              ["Immagine", "Ground truth", "FCN-16s, solo CE", "Classi sottili"], "ce_missed.png",
              legend=[Patch(color=(0.9, 0.1, 0.1), label="palo, semaforo o cartello mancato"),
                      Patch(color=(0.1, 0.69, 0.48), label="trovato")])
    plot_rows([[d["image"], *(decode_segmap(d[k]) for k in ("mask", "FCN-16s", "FCN-16s + Dice"))]
               for d in pick(CE_DICE)],
              ["Immagine", "Ground truth", "FCN-16s, solo CE", "FCN-16s, CE + Dice"], "compare_ce_dice.png")
    plot_rows([[data[i]["image"], decode_segmap(data[i]["mask"]), decode_segmap(data[i]["FCN-8s + Dice"])]
               for i in UNRESOLVED], ["Immagine", "Ground truth", "FCN-8s, CE + Dice"], "unresolved.png")
    for d in pick(CE_DICE):  # quanto cambia nelle scene mostrate
        thin = np.isin(d["mask"], THIN_CLASSES)
        print("classi sottili trovate:", {k: round(float((d[k] == d["mask"])[thin].mean()), 2) for k in NETS})


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, _, test = split_train_val_test()
    ds = CityscapeDataset(*test, get_val_transforms(conf.IMAGENET_MEAN, conf.IMAGENET_STD))
    if not ANALYSIS_FILE.exists():
        ANALYSIS_FILE.write_text(json.dumps(analyze_test(ds), indent=2, default=float))
    analysis = json.loads(ANALYSIS_FILE.read_text())

    metrics = load_test_metrics()
    plot_iou_32s(metrics["FCN-32s"])
    plot_ce_pred_gt(metrics["FCN-16s"])
    plot_iou_pair(metrics, "FCN-16s", "FCN-16s + Dice", "iou_ce_vs_dice.png")
    plot_border_interior(analysis["error_rate"])
    plot_broken_objects(analysis["objects_8s"])
    plot_examples(ds)
    print(f"Figure salvate in {OUT_DIR}")


if __name__ == "__main__":
    main()
