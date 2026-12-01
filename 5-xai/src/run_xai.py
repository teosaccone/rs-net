"""Pipeline completa Activation Maximization per FCN-8s e FCN-32s (pronta per Kaggle).

Esecuzione tipica su Kaggle (dalla root della repo o da 5-xai/src):
    python run_xai.py
    python run_xai.py --fcn8s-ckpt /kaggle/input/.../fcn8s.pth --fcn32s-ckpt /kaggle/input/.../fcn32s.pth
    python run_xai.py --quick   # test rapido a bassa iterazione
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

import xai_conf
from activation_maximization import AMResult, ActivationMaximization, ActivationMaximizationConfig
from filter_selection import find_top_activating_patches, select_filters_data_free
from model_loader import discover_checkpoints, load_fcn_model


def _save_tile(img_np: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(img_np * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(arr).save(path)


def _render_grid(
    rows_images: list[list[np.ndarray]],
    row_labels: list[str],
    col_labels: list[str] | list[list[str]],
    title: str,
    save_path: Path,
    cell_size: tuple[float, float] = (3.0, 3.0),
) -> None:
    """Salva una griglia matplotlib pulita di immagini RGB [0, 1] con titoli per riga/colonna."""
    n_rows = len(rows_images)
    n_cols = max((len(r) for r in rows_images), default=0)
    if n_rows == 0 or n_cols == 0:
        return

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(cell_size[0] * n_cols, cell_size[1] * n_rows), squeeze=False
    )
    per_cell_titles = isinstance(col_labels[0], list) if col_labels else False

    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            if c < len(rows_images[r]):
                ax.imshow(rows_images[r][c])
                if per_cell_titles:
                    ax.set_title(col_labels[r][c], fontsize=9)  # type: ignore[index]
                elif r == 0 and c < len(col_labels):
                    ax.set_title(str(col_labels[c]), fontsize=10)
            else:
                ax.axis("off")
                continue

            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0 and r < len(row_labels):
                ax.set_ylabel(row_labels[r], fontsize=10, rotation=90, labelpad=8)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _record_result(
    summary_list: list[dict[str, Any]],
    tiles_dir: Path,
    tag: str,
    arch: str,
    res: AMResult,
    label: str,
) -> None:
    tile_path = tiles_dir / f"{tag}.png"
    _save_tile(res.image_np, tile_path)
    summary_list.append({
        "tag": tag,
        "arch": arch,
        "label": label,
        "layer": res.layer_name,
        "target_idx": res.target_idx,
        "activation_shape": list(res.activation_shape),
        "initial_activation": round(res.initial_activation, 4),
        "final_activation": round(res.final_activation, 4),
        "final_tv": round(res.history["tv_loss"][-1], 5) if res.history["tv_loss"] else None,
        "tile": str(tile_path.name),
    })


def run_ablation_priors(
    am: ActivationMaximization,
    arch: str,
    class_names: list[str],
    steps: int,
    input_size: tuple[int, int],
    seed: int,
    out_dir: Path,
    records: list[dict[str, Any]],
) -> None:
    """Esperimento 1: confronto pixel raw vs pixel regolarizzato vs Fourier preconditioned."""
    car_idx = class_names.index("car") if "car" in class_names else 0
    ch_mid = select_filters_data_free(am.model, "backbone.features.15", n_filters=1, input_size=input_size, seed=seed)[0]
    ch_deep = select_filters_data_free(am.model, "backbone.features.29", n_filters=1, input_size=input_size, seed=seed)[0]

    targets = [
        ("backbone.features.15", ch_mid, "mean", f"conv3_3 ch {ch_mid}"),
        ("backbone.features.29", ch_deep, "mean", f"conv5_3 ch {ch_deep}"),
        ("output", car_idx, "contrast", f"output '{class_names[car_idx]}'"),
    ]
    variants = [
        ("Pixel raw", ActivationMaximizationConfig(
            input_size=input_size, steps=steps, lr=0.08, param_mode="pixel",
            tv_weight=0.0, l2_weight=0.0, jitter_px=0, scale_range=(1.0, 1.0), rotate_deg=0.0, seed=seed
        )),
        ("Pixel + TV/L2/Jitter", ActivationMaximizationConfig(
            input_size=input_size, steps=steps, lr=0.08, param_mode="pixel",
            tv_weight=2.0, l2_weight=0.2, jitter_px=6, scale_range=(0.95, 1.05), rotate_deg=3.0, seed=seed
        )),
        ("Fourier + TV/L2/Jitter", ActivationMaximizationConfig(
            input_size=input_size, steps=steps, lr=0.05, param_mode="fourier",
            tv_weight=1.5, l2_weight=0.2, jitter_px=6, scale_range=(0.95, 1.05), rotate_deg=3.0, seed=seed
        )),
    ]

    grid_imgs: list[list[np.ndarray]] = []
    curves: dict[str, dict[str, list[float]]] = {}
    for layer_name, idx, obj_mode, row_label in targets:
        row: list[np.ndarray] = []
        for var_name, base_cfg in variants:
            cfg = ActivationMaximizationConfig(**{**base_cfg.__dict__, "objective_mode": obj_mode})
            res = am.maximize(layer_name, idx, cfg)
            row.append(res.image_np)
            tag = f"exp1_{arch}_{layer_name.replace('.', '_')}_{idx}_{var_name.lower().replace(' ', '_').replace('/', '_')}"
            _record_result(records, out_dir / "tiles", tag, arch, res, f"{row_label} | {var_name}")
            if layer_name == "output":
                curves[var_name] = res.history
        grid_imgs.append(row)

    _render_grid(
        grid_imgs,
        row_labels=[t[3] for t in targets],
        col_labels=[v[0] for v in variants],
        title=f"Esperimento 1 ({arch.upper()}): Ablation dei prior di regolarizzazione",
        save_path=out_dir / "exp1_ablation_priors.png",
    )

    if curves:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        for name, hist in curves.items():
            ax1.plot(hist["objective"], label=name, linewidth=1.8)
            ax2.plot(hist["tv_loss"], label=name, linewidth=1.8)
        ax1.set(xlabel="step", ylabel="objective", title="Crescita obiettivo (classe 'car')")
        ax2.set(xlabel="step", ylabel="TV loss", title="Total Variation lungo i passi")
        for ax in (ax1, ax2):
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "exp1_optimization_curves.png", dpi=150)
        plt.close(fig)


def run_layer_hierarchy(
    am: ActivationMaximization,
    arch: str,
    n_filters: int,
    steps: int,
    input_size: tuple[int, int],
    seed: int,
    out_dir: Path,
    records: list[dict[str, Any]],
) -> dict[str, list[int]]:
    """Esperimento 2: visualizzazione gerarchica per strati (mean + center RF)."""
    selected_map: dict[str, list[int]] = {}
    mean_rows: list[list[np.ndarray]] = []
    mean_titles: list[list[str]] = []
    mean_row_labels: list[str] = []

    cfg_mean = ActivationMaximizationConfig(
        input_size=input_size, steps=steps, lr=0.05, param_mode="fourier",
        objective_mode="mean", tv_weight=1.5, l2_weight=0.2, jitter_px=6, seed=seed
    )

    for layer_name, short_label, role in xai_conf.SELECTED_LAYERS:
        channels = select_filters_data_free(am.model, layer_name, n_filters=n_filters, input_size=input_size, seed=seed)
        selected_map[layer_name] = channels
        row_imgs: list[np.ndarray] = []
        row_titles: list[str] = []
        for ch in channels:
            res = am.maximize(layer_name, ch, cfg_mean)
            row_imgs.append(res.image_np)
            row_titles.append(f"ch {ch} (act {res.final_activation:.2f})")
            _record_result(records, out_dir / "tiles", f"exp2_mean_{arch}_{short_label}_ch{ch}", arch, res, f"{short_label} ch {ch}")
        mean_rows.append(row_imgs)
        mean_titles.append(row_titles)
        mean_row_labels.append(f"{short_label}\n({role})")

    _render_grid(
        mean_rows,
        row_labels=mean_row_labels,
        col_labels=mean_titles,
        title=f"Esperimento 2 ({arch.upper()}): Gerarchia delle feature per profondità (spatial mean)",
        save_path=out_dir / f"exp2_hierarchy_{arch}.png",
        cell_size=(2.8, 2.8),
    )

    # Focus sul singolo neurone centrale (campo recettivo localizzato) per i layer medio-profondi
    rf_layers = [
        ("backbone.features.15", "conv3_3"),
        ("backbone.features.22", "conv4_3"),
        ("backbone.features.29", "conv5_3"),
        ("head.drop6", "fc6_relu"),
    ]
    cfg_center = ActivationMaximizationConfig(
        input_size=input_size, steps=steps, lr=0.05, param_mode="fourier",
        objective_mode="center", tv_weight=1.5, l2_weight=0.35, jitter_px=3,
        scale_range=(1.0, 1.0), rotate_deg=0.0, seed=seed
    )
    rf_rows: list[list[np.ndarray]] = []
    rf_titles: list[list[str]] = []
    for layer_name, short_label in rf_layers:
        row_imgs, row_titles = [], []
        for ch in selected_map[layer_name]:
            res = am.maximize(layer_name, ch, cfg_center)
            row_imgs.append(res.image_np)
            row_titles.append(f"ch {ch} (RF center)")
            _record_result(records, out_dir / "tiles", f"exp2_center_{arch}_{short_label}_ch{ch}", arch, res, f"{short_label} center ch {ch}")
        rf_rows.append(row_imgs)
        rf_titles.append(row_titles)

    _render_grid(
        rf_rows,
        row_labels=[lbl for _, lbl in rf_layers],
        col_labels=rf_titles,
        title=f"Esperimento 2b ({arch.upper()}): Campo recettivo del neurone centrale",
        save_path=out_dir / f"exp2_center_rf_{arch}.png",
        cell_size=(2.8, 2.8),
    )
    return selected_map


def run_backbone_comparison(
    models: dict[str, tuple[torch.nn.Module, dict[str, Any]]],
    ref_channels: dict[str, list[int]],
    steps: int,
    input_size: tuple[int, int],
    seed: int,
    out_dir: Path,
    records: list[dict[str, Any]],
) -> None:
    """Confronto diretto FCN-8s vs FCN-32s sugli stessi indici di filtro nella backbone."""
    if "fcn8s" not in models or "fcn32s" not in models:
        return

    compare_layers = [
        ("backbone.features.3", "conv1_2"),
        ("backbone.features.15", "conv3_3"),
        ("backbone.features.29", "conv5_3"),
        ("head.drop7", "fc7_relu"),
    ]
    am32 = ActivationMaximization(models["fcn32s"][0])
    am8 = ActivationMaximization(models["fcn8s"][0])
    cfg = ActivationMaximizationConfig(
        input_size=input_size, steps=steps, lr=0.05, param_mode="fourier",
        objective_mode="mean", tv_weight=1.5, l2_weight=0.2, jitter_px=6, seed=seed
    )

    rows_imgs: list[list[np.ndarray]] = []
    col_titles: list[list[str]] = []
    row_labels: list[str] = []
    for layer_name, short_label in compare_layers:
        chs = ref_channels[layer_name][:2]
        for ch in chs:
            r32 = am32.maximize(layer_name, ch, cfg)
            r8 = am8.maximize(layer_name, ch, cfg)
            rows_imgs.append([r32.image_np, r8.image_np])
            col_titles.append([f"FCN-32s (act {r32.final_activation:.2f})", f"FCN-8s (act {r8.final_activation:.2f})"])
            row_labels.append(f"{short_label} ch {ch}")
            _record_result(records, out_dir / "tiles", f"exp2_cmp_fcn32s_{short_label}_ch{ch}", "fcn32s", r32, f"cmp {short_label} ch {ch}")
            _record_result(records, out_dir / "tiles", f"exp2_cmp_fcn8s_{short_label}_ch{ch}", "fcn8s", r8, f"cmp {short_label} ch {ch}")

    _render_grid(
        rows_imgs,
        row_labels=row_labels,
        col_labels=col_titles,
        title="Esperimento 2c: Confronto filtri condivisi FCN-32s vs FCN-8s",
        save_path=out_dir / "exp2_backbone_fcn8s_vs_fcn32s.png",
        cell_size=(3.1, 2.8),
    )


def run_class_comparison(
    models: dict[str, tuple[torch.nn.Module, dict[str, Any]]],
    steps: int,
    seed: int,
    out_dir: Path,
    records: list[dict[str, Any]],
) -> None:
    """Esperimento 3: AM delle regioni semantiche di classe (FCN-32s vs FCN-8s)."""
    first_info = next(iter(models.values()))[1]
    class_names = first_info["class_names"]
    selected = [(c, class_names.index(c)) for c in xai_conf.SELECTED_CLASS_NAMES if c in class_names]
    if not selected:
        selected = [(name, idx) for idx, name in enumerate(class_names[:8])]

    arches = [a for a in ("fcn32s", "fcn8s") if a in models]
    ams = {a: ActivationMaximization(models[a][0]) for a in arches}

    cfg_sq = ActivationMaximizationConfig(
        input_size=xai_conf.TARGET_INPUT_SIZE, steps=steps, lr=0.05, param_mode="fourier",
        objective_mode="contrast", contrast_weight=0.5, tv_weight=1.5, l2_weight=0.2, jitter_px=8, seed=seed
    )

    rows_imgs: list[list[np.ndarray]] = []
    col_titles: list[list[str]] = []
    for arch in arches:
        row_imgs, row_titles = [], []
        for cls_name, cls_idx in selected:
            res = ams[arch].maximize("output", cls_idx, cfg_sq)
            row_imgs.append(res.image_np)
            row_titles.append(f"{cls_name} ({res.final_activation:.2f})")
            _record_result(records, out_dir / "tiles", f"exp3_{arch}_cls_{cls_name.replace(' ', '_')}", arch, res, f"output {cls_name}")
        rows_imgs.append(row_imgs)
        col_titles.append(row_titles)

    _render_grid(
        rows_imgs,
        row_labels=[a.upper() for a in arches],
        col_labels=col_titles,
        title="Esperimento 3: Regioni semantiche per classe (output finale, contrastivo)",
        save_path=out_dir / "exp3_classes_fcn32s_vs_fcn8s.png",
        cell_size=(2.6, 2.6),
    )

    # Versione panoramica 256x512 (uguale a conf.CROP_SIZE del training su Cityscapes)
    wide_names = [c for c in ("road", "building", "car", "pole") if c in class_names]
    if wide_names:
        cfg_wide = ActivationMaximizationConfig(
            input_size=xai_conf.SCENE_INPUT_SIZE, steps=steps, lr=0.05, param_mode="fourier",
            objective_mode="contrast", contrast_weight=0.5, tv_weight=1.5, l2_weight=0.2, jitter_px=8, seed=seed
        )
        w_rows, w_titles = [], []
        for arch in arches:
            row_imgs, row_titles = [], []
            for cls_name in wide_names:
                res = ams[arch].maximize("output", class_names.index(cls_name), cfg_wide)
                row_imgs.append(res.image_np)
                row_titles.append(f"{cls_name} (256x512)")
                _record_result(records, out_dir / "tiles", f"exp3_wide_{arch}_{cls_name}", arch, res, f"wide output {cls_name}")
            w_rows.append(row_imgs)
            w_titles.append(row_titles)

        _render_grid(
            w_rows,
            row_labels=[a.upper() for a in arches],
            col_labels=w_titles,
            title="Esperimento 3b: Scene semantiche in formato training (256x512)",
            save_path=out_dir / "exp3_classes_wide_256x512.png",
            cell_size=(4.4, 2.4),
        )


def run_fcn8s_skip_dissection(
    models: dict[str, tuple[torch.nn.Module, dict[str, Any]]],
    steps: int,
    input_size: tuple[int, int],
    seed: int,
    out_dir: Path,
    records: list[dict[str, Any]],
) -> None:
    """Esperimento 4: dissezione dei 3 rami di FCN-8s (score_fr, score_pool4, score_pool3, output)."""
    if "fcn8s" not in models:
        return
    model, info = models["fcn8s"]
    class_names = info["class_names"]
    classes = [c for c in xai_conf.SKIP_COMPARE_CLASS_NAMES if c in class_names]
    if not classes:
        classes = class_names[:3]

    branches = [
        ("head.score_fr", "score_fr (x32)"),
        ("score_pool4", "score_pool4 (x16)"),
        ("score_pool3", "score_pool3 (x8)"),
        ("output", "output fuso (FCN-8s)"),
    ]
    am = ActivationMaximization(model)
    cfg = ActivationMaximizationConfig(
        input_size=input_size, steps=steps, lr=0.05, param_mode="fourier",
        objective_mode="contrast", contrast_weight=0.5, tv_weight=1.5, l2_weight=0.2, jitter_px=6, seed=seed
    )

    rows_imgs: list[list[np.ndarray]] = []
    col_titles: list[list[str]] = []
    for cls_name in classes:
        cls_idx = class_names.index(cls_name)
        row_imgs, row_titles = [], []
        for layer_name, branch_label in branches:
            res = am.maximize(layer_name, cls_idx, cfg)
            row_imgs.append(res.image_np)
            row_titles.append(f"{branch_label}\n(act {res.final_activation:.2f})")
            _record_result(records, out_dir / "tiles", f"exp4_skip_{cls_name}_{layer_name.replace('.', '_')}", "fcn8s", res, f"skip {cls_name} @ {branch_label}")
        rows_imgs.append(row_imgs)
        col_titles.append(row_titles)

    _render_grid(
        rows_imgs,
        row_labels=classes,
        col_labels=col_titles,
        title="Esperimento 4 (FCN-8s): Contributo degli skip connection per classe",
        save_path=out_dir / "exp4_fcn8s_skip_dissection.png",
        cell_size=(3.0, 3.0),
    )


def run_optional_real_comparison(
    models: dict[str, tuple[torch.nn.Module, dict[str, Any]]],
    ref_channels: dict[str, list[int]],
    data_root: Path | None,
    steps: int,
    input_size: tuple[int, int],
    seed: int,
    out_dir: Path,
    records: list[dict[str, Any]],
) -> None:
    """Esperimento 5 (opzionale): affianca le patch reali di Cityscapes più attivanti alle immagini AM."""
    if data_root is None or not ref_channels:
        return
    arch = "fcn8s" if "fcn8s" in models else next(iter(models))
    model = models[arch][0]
    am = ActivationMaximization(model)
    cfg = ActivationMaximizationConfig(
        input_size=input_size, steps=steps, lr=0.05, param_mode="fourier",
        objective_mode="mean", tv_weight=1.5, l2_weight=0.2, jitter_px=6, seed=seed
    )

    probe_layers = [("backbone.features.15", "conv3_3"), ("backbone.features.22", "conv4_3"), ("backbone.features.29", "conv5_3")]
    rows_imgs, col_titles, row_labels = [], [], []
    for layer_name, short_label in probe_layers:
        if layer_name not in ref_channels:
            continue
        chs = ref_channels[layer_name][:2]
        patches = find_top_activating_patches(model, data_root, layer_name, chs)
        for ch in chs:
            patch_info = patches.get(ch)
            if not patch_info or patch_info["patch_np"] is None:
                continue
            res = am.maximize(layer_name, ch, cfg)
            rows_imgs.append([patch_info["patch_np"], res.image_np])
            col_titles.append([f"Patch reale ({patch_info['max_val']:.1f})", f"AM sintetica ({res.final_activation:.2f})"])
            row_labels.append(f"{short_label} ch {ch}")
            _record_result(records, out_dir / "tiles", f"exp5_am_{arch}_{short_label}_ch{ch}", arch, res, f"real vs AM {short_label} ch {ch}")

    if rows_imgs:
        _render_grid(
            rows_imgs,
            row_labels=row_labels,
            col_labels=col_titles,
            title=f"Esperimento 5 ({arch.upper()}): Top-activating patch reali vs Activation Maximization",
            save_path=out_dir / "exp5_real_vs_synthetic.png",
            cell_size=(3.2, 2.8),
        )


def run_center_ch0_all_layers(
    models: dict[str, tuple[torch.nn.Module, dict[str, Any]]],
    steps: int,
    input_size: tuple[int, int],
    seed: int,
    out_dir: Path,
    records: list[dict[str, Any]],
) -> None:
    """Modalità semplificata: singolo neurone centrale (`center`) del canale 0 per ogni layer."""
    results_by_arch: dict[str, dict[str, tuple[AMResult, str]]] = {}

    for arch, (model, _info) in models.items():
        am = ActivationMaximization(model)
        layers = list(xai_conf.ALL_CENTER_CH0_LAYERS)
        if arch == "fcn8s":
            # Inserisce score_pool4 e score_pool3 prima di output
            layers = layers[:-1] + xai_conf.FCN8S_SKIP_LAYERS + layers[-1:]

        arch_map: dict[str, tuple[AMResult, str]] = {}
        tiles: list[np.ndarray] = []
        titles: list[str] = []

        for layer_name, short_label, stride in layers:
            # Nei layer iniziali a campo recettivo piccolo si evita jitter eccessivo per non sfocare i bordi.
            jitter = 0 if stride <= 2 else 2
            cfg = ActivationMaximizationConfig(
                input_size=input_size,
                steps=steps,
                lr=0.05,
                param_mode="fourier",
                objective_mode="center",
                tv_weight=1.5,
                l2_weight=0.35,
                jitter_px=jitter,
                scale_range=(1.0, 1.0),
                rotate_deg=0.0,
                seed=seed,
            )
            res = am.maximize(layer_name, target_idx=0, cfg=cfg)
            arch_map[layer_name] = (res, short_label)
            tiles.append(res.image_np)
            titles.append(f"{short_label} | ch 0\n(act {res.final_activation:.2f})")
            _record_result(
                records,
                out_dir / "tiles",
                f"center_ch0_{arch}_{short_label}",
                arch,
                res,
                f"center ch 0 @ {short_label}",
            )

        results_by_arch[arch] = arch_map
        n_cols = 5
        rows_imgs = [tiles[i : i + n_cols] for i in range(0, len(tiles), n_cols)]
        rows_titles = [titles[i : i + n_cols] for i in range(0, len(titles), n_cols)]
        _render_grid(
            rows_imgs,
            row_labels=[f"blocco {i + 1}" for i in range(len(rows_imgs))],
            col_labels=rows_titles,
            title=f"{arch.upper()} — Neurone centrale (`center`), canale 0 per ogni layer",
            save_path=out_dir / f"exp_center_ch0_{arch}.png",
            cell_size=(2.8, 2.9),
        )

    # Confronto diretto tra FCN-32s e FCN-8s su tutti i layer condivisi
    if "fcn8s" in results_by_arch and "fcn32s" in results_by_arch:
        cmp_rows: list[list[np.ndarray]] = []
        cmp_titles: list[list[str]] = []
        cmp_labels: list[str] = []
        for layer_name, short_label, _ in xai_conf.ALL_CENTER_CH0_LAYERS:
            r32, _ = results_by_arch["fcn32s"][layer_name]
            r8, _ = results_by_arch["fcn8s"][layer_name]
            cmp_rows.append([r32.image_np, r8.image_np])
            cmp_titles.append([
                f"FCN-32s (act {r32.final_activation:.2f})",
                f"FCN-8s (act {r8.final_activation:.2f})",
            ])
            cmp_labels.append(f"{short_label} (ch 0)")

        _render_grid(
            cmp_rows,
            row_labels=cmp_labels,
            col_labels=cmp_titles,
            title="FCN-32s vs FCN-8s — Neurone centrale (`center`), canale 0 per ogni layer",
            save_path=out_dir / "exp_center_ch0_fcn32s_vs_fcn8s.png",
            cell_size=(3.0, 2.6),
        )


def run_output_all_classes(
    models: dict[str, tuple[torch.nn.Module, dict[str, Any]]],
    steps: int,
    input_size: tuple[int, int],
    seed: int,
    out_dir: Path,
    records: list[dict[str, Any]],
) -> None:
    """Genera e plotta in un unico file le mappe AM di tutti i 19 canali del layer 'output'."""
    arches = [a for a in ("fcn32s", "fcn8s") if a in models]
    first_info = models[arches[0]][1]
    n_class = int(first_info["n_class"])
    class_names = list(first_info["class_names"])

    cfg = ActivationMaximizationConfig(
        input_size=input_size,
        steps=steps,
        lr=0.05,
        param_mode="fourier",
        objective_mode="contrast",
        contrast_weight=0.5,
        tv_weight=1.5,
        l2_weight=0.2,
        jitter_px=6,
        seed=seed,
    )

    per_arch: dict[str, list[AMResult]] = {}
    for arch in arches:
        am = ActivationMaximization(models[arch][0])
        res_list: list[AMResult] = []
        for idx in range(n_class):
            cls_name = class_names[idx]
            res = am.maximize("output", target_idx=idx, cfg=cfg)
            res_list.append(res)
            _record_result(
                records,
                out_dir / "tiles",
                f"output_all_{arch}_ch{idx:02d}_{cls_name.replace(' ', '_')}",
                arch,
                res,
                f"output ch {idx} ({cls_name})",
            )
        per_arch[arch] = res_list

    rows_imgs: list[list[np.ndarray]] = []
    rows_titles: list[list[str]] = []

    if len(arches) == 2:
        half = (n_class + 1) // 2
        for r in range(half):
            row_i: list[np.ndarray] = []
            row_t: list[str] = []
            for idx in (r, r + half):
                if idx >= n_class:
                    continue
                cls_name = class_names[idx]
                for arch in arches:
                    res = per_arch[arch][idx]
                    row_i.append(res.image_np)
                    row_t.append(f"ch {idx}: {cls_name} | {arch.upper()}\n(act {res.final_activation:.2f})")
            rows_imgs.append(row_i)
            rows_titles.append(row_t)
        title = f"Layer 'output' — Tutti i {n_class} canali (FCN-32s vs FCN-8s)"
        cell_size = (2.8, 2.9)
    else:
        arch = arches[0]
        n_cols = 5
        for start in range(0, n_class, n_cols):
            chunk = range(start, min(start + n_cols, n_class))
            rows_imgs.append([per_arch[arch][idx].image_np for idx in chunk])
            rows_titles.append([
                f"ch {idx}: {class_names[idx]}\n(act {per_arch[arch][idx].final_activation:.2f})"
                for idx in chunk
            ])
        title = f"{arch.upper()} — Layer 'output': tutti i {n_class} canali"
        cell_size = (2.8, 2.9)

    _render_grid(
        rows_imgs,
        row_labels=[],
        col_labels=rows_titles,
        title=title,
        save_path=out_dir / f"exp_output_all_{n_class}_classes.png",
        cell_size=cell_size,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Activation Maximization per FCN-8s e FCN-32s (Kaggle-ready).")
    parser.add_argument(
        "--mode",
        choices=("center-ch0", "full"),
        default="center-ch0",
        help="'center-ch0' (default): singolo neurone centrale del canale 0 per ogni layer; 'full': suite completa.",
    )
    parser.add_argument("--fcn8s-ckpt", type=Path, default=None, help="Percorso esplicito al checkpoint FCN-8s.")
    parser.add_argument("--fcn32s-ckpt", type=Path, default=None, help="Percorso esplicito al checkpoint FCN-32s.")
    parser.add_argument("--output-dir", type=Path, default=xai_conf.OUTPUT_DIR, help="Directory di output.")
    parser.add_argument("--data-root", type=Path, default=None, help="Percorso opzionale Cityscapes (solo per Exp 5 in --mode full).")
    parser.add_argument("--steps", type=int, default=260, help="Iterazioni di ottimizzazione per target.")
    parser.add_argument("--n-filters", type=int, default=4, help="Numero di filtri per layer in Exp 2 (--mode full).")
    parser.add_argument("--img-size", type=int, nargs=2, default=list(xai_conf.TARGET_INPUT_SIZE), metavar=("H", "W"))
    parser.add_argument("--seed", type=int, default=xai_conf.SEED)
    parser.add_argument("--skip-data", action="store_true", help="Forza modalità data-free anche se DATA_ROOT esiste.")
    parser.add_argument("--quick", action="store_true", help="Esecuzione veloce di controllo (80 step, 2 filtri).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    steps = 80 if args.quick else args.steps
    n_filters = 2 if args.quick else args.n_filters
    input_size = (int(args.img_size[0]), int(args.img_size[1]))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"Modalità: {args.mode} | Kaggle: {xai_conf.ON_KAGGLE} | CUDA: {torch.cuda.is_available()} | Output: {out_dir}")

    found, warnings = discover_checkpoints(args.fcn8s_ckpt, args.fcn32s_ckpt)
    for w in warnings:
        print(f"[AVVISO] {w}")
    if not found:
        raise FileNotFoundError(
            "Nessun checkpoint FCN valido trovato. Passa --fcn8s-ckpt / --fcn32s-ckpt oppure "
            "allega il dataset Kaggle in /kaggle/input/ o in 5-xai/models/."
        )

    models: dict[str, tuple[torch.nn.Module, dict[str, Any]]] = {}
    for arch, ckpt_info in found.items():
        model, loaded_info = load_fcn_model(ckpt_info["path"], expected_arch=arch)
        models[arch] = (model, loaded_info)
        print(f"Caricato {arch.upper()} da '{loaded_info['path']}' | classi={loaded_info['n_class']} | device={loaded_info['device']}")

    if len(models) < 2:
        missing = {"fcn8s", "fcn32s"} - set(models)
        print(f"[AVVISO] Manca il checkpoint valido per {sorted(missing)}: i confronti cross-modello verranno saltati.")

    records: list[dict[str, Any]] = []
    primary_arch = "fcn8s" if "fcn8s" in models else next(iter(models))
    primary_model, primary_info = models[primary_arch]
    selected_by_arch: dict[str, dict[str, list[int]]] = {}

    if args.mode == "center-ch0":
        run_center_ch0_all_layers(models, steps, input_size, args.seed, out_dir, records)
    else:
        # Esperimento 1: ablation prior
        run_ablation_priors(
            ActivationMaximization(primary_model),
            primary_arch,
            primary_info["class_names"],
            steps,
            input_size,
            args.seed,
            out_dir,
            records,
        )

        # Esperimento 2: gerarchia dei layer per ciascun modello e confronto backbone condiviso
        for arch, (model, _info) in models.items():
            selected_by_arch[arch] = run_layer_hierarchy(
                ActivationMaximization(model), arch, n_filters, steps, input_size, args.seed, out_dir, records
            )
        ref_channels = selected_by_arch.get("fcn8s", selected_by_arch[primary_arch])
        run_backbone_comparison(models, ref_channels, steps, input_size, args.seed, out_dir, records)

        # Esperimento 3: confronto classi FCN-32s vs FCN-8s
        run_class_comparison(models, steps, args.seed, out_dir, records)

        # Esperimento 4: dissezione degli skip di FCN-8s
        run_fcn8s_skip_dissection(models, steps, input_size, args.seed, out_dir, records)

        # Esperimento 5: confronto opzionale con patch reali (solo se DATA_ROOT disponibile)
        data_root = None if args.skip_data else (args.data_root or xai_conf.find_cityscapes_data_root())
        if data_root is not None:
            print(f"Trovato dataset Cityscapes in '{data_root}': esecuzione Exp 5 (real vs synthetic)...")
            run_optional_real_comparison(models, ref_channels, data_root, steps, input_size, args.seed, out_dir, records)

    # Tutti i 19 canali del layer 'output' in un unico file dedicato
    run_output_all_classes(models, steps, input_size, args.seed, out_dir, records)

    elapsed = time.perf_counter() - t0
    summary = {
        "mode": args.mode,
        "on_kaggle": xai_conf.ON_KAGGLE,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_seconds": round(elapsed, 2),
        "steps": steps,
        "n_filters": n_filters,
        "input_size": list(input_size),
        "checkpoints": {
            arch: {
                "path": str(info["path"]),
                "n_class": info["n_class"],
                "size_bytes": info["size_bytes"],
            }
            for arch, (_, info) in models.items()
        },
        "warnings": warnings,
        "selected_channels": selected_by_arch,
        "results": records,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nCompletato in {elapsed:.1f}s. Output salvati in: {out_dir}")


if __name__ == "__main__":
    main()
