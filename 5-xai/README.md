# 5 — Explainable AI (Activation Maximization su FCN-8s e FCN-32s)

Implementazione in PyTorch puro di **Activation Maximization** per visualizzare e confrontare le feature apprese da **FCN-8s** e **FCN-32s** (addestrate su Cityscapes), progettata per essere eseguita su **Kaggle**.

## Struttura di `5-xai/`

- [`src/xai_conf.py`](src/xai_conf.py): configurazione Kaggle-first (`/kaggle/working/outputs/xai`, auto-discovery in `/kaggle/input`), layer e classi target.
- [`src/model_loader.py`](src/model_loader.py): ispezione integrità dei `.pth`, rilevamento automatico architettura (`fcn8s`/`fcn32s`) e numero classi, preparazione del modello (`eval()`, `requires_grad_(False)`, `ReLU.inplace = False`).
- [`src/activation_maximization.py`](src/activation_maximization.py): `FeatureHook`, parameterizzazione in frequenza 2D (`torch.fft.irfft2`) con decorrelazione colore opponent-color (`color_decorrelate=True`) e regolarizzazione sui logit pre-sigmoid (per evitare colori neon), parameterizzazione pixel (baseline), obiettivi `mean`/`center`/`contrast`, Total Variation + L2 + transformation robustness.
- [`src/filter_selection.py`](src/filter_selection.py): selezione automatica data-free di canali attivi e diversificati (MMR coseno) + confronto opzionale con patch reali se `DATA_ROOT` è disponibile.
- [`src/run_xai.py`](src/run_xai.py): runner completo con modalità di default `--mode center-ch0` (singolo neurone centrale del canale `0` per ogni layer: `exp_center_ch0_<arch>.png`, `exp_center_ch0_fcn32s_vs_fcn8s.png`), tutti i `19` canali di `output` (`exp_output_all_19_classes.png`), altri canali casuali di `head.score_fr` (`exp_score_fr_channels.png`, personalizzabile con `--extra-layer` / `--extra-n`), più `--mode full` per la suite completa (`exp1`..`exp5`) e `summary.json`.
- [`kaggle_activation_maximization.ipynb`](kaggle_activation_maximization.ipynb): notebook pronto per Kaggle GPU.

## Esecuzione su Kaggle

> **Nota sui file `.pth`**: `.gitignore` esclude `*.pth` e `outputs/`, quindi i checkpoint non vengono tracciati su GitHub. Su Kaggle vanno allegati come **Kaggle Dataset** (in `/kaggle/input/...`).

### Opzione A — Notebook Kaggle (consigliata)
1. Carica o apri [`kaggle_activation_maximization.ipynb`](kaggle_activation_maximization.ipynb) su Kaggle con GPU attiva (`T4` o `P100`).
2. Allega un Kaggle Dataset contenente i checkpoint `fcn8s.pth` e `fcn32s.pth` (opzionalmente anche Cityscapes per l'esperimento 5).
3. Esegui tutte le celle: il notebook clona la repo (o legge i sorgenti da `/kaggle/input`), lancia `run_xai.py` e mostra tutte le figure generate in `/kaggle/working/outputs/xai/`.

### Opzione B — Script CLI su Kaggle
```bash
git clone --branch dev https://github.com/teosaccone/rs-net.git
cd rs-net
python 5-xai/src/run_xai.py \
  --fcn8s-ckpt /kaggle/input/<dataset>/fcn8s.pth \
  --fcn32s-ckpt /kaggle/input/<dataset>/fcn32s.pth
```
Se i file `.pth` sono in `/kaggle/input/`, `--fcn8s-ckpt` e `--fcn32s-ckpt` possono anche essere omessi (auto-discovery tramite ispezione dello `state_dict`).
