# 5 — Explainable AI (Activation Maximization su FCN-8s e FCN-32s)

Implementazione in PyTorch puro di **Activation Maximization** per visualizzare e confrontare le feature apprese da **FCN-8s** e **FCN-32s** (addestrate su Cityscapes), progettata per essere eseguita su **Kaggle**.

## Struttura di `5-xai/`

- [`src/xai_conf.py`](src/xai_conf.py): configurazione Kaggle-first (`/kaggle/working/outputs/xai`, auto-discovery in `/kaggle/input`), layer e classi target.
- [`src/model_loader.py`](src/model_loader.py): ispezione integrità dei `.pth`, rilevamento automatico architettura (`fcn8s`/`fcn32s`) e numero classi, preparazione del modello (`eval()`, `requires_grad_(False)`, `ReLU.inplace = False`).
- [`src/activation_maximization.py`](src/activation_maximization.py): `FeatureHook`, parameterizzazione in frequenza 2D (`torch.fft.irfft2`), parameterizzazione pixel (baseline), obiettivi `mean`/`center`/`contrast`, Total Variation + L2 + transformation robustness (jitter, micro-scale, micro-rotazione).
- [`src/filter_selection.py`](src/filter_selection.py): selezione automatica data-free di canali attivi e diversificati (MMR coseno) + confronto opzionale con patch reali se `DATA_ROOT` è disponibile.
- [`src/run_xai.py`](src/run_xai.py): runner completo degli esperimenti (`exp1_ablation_priors`, `exp2_hierarchy_*`, `exp2_center_rf_*`, `exp2_backbone_fcn8s_vs_fcn32s`, `exp3_classes_*`, `exp4_fcn8s_skip_dissection`, `summary.json`).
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
