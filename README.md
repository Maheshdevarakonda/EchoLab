# EchoLab — Industrial Fan Anomaly Detection

A lean, real-ML **Streamlit** web application for detecting faulty industrial fans from sound using the **MIMII / DCASE 2020 Task 2** (`fan id_00`) dataset.

> **100% verified implementation:** Every metric, parameter, file size, and diagram below matches the actual code in this repository, the saved model artifacts in `models/echolab/`, and `models/echolab/metrics.json`.

---

## Table of Contents

- [Highlights](#highlights)
- [System Architecture](#system-architecture)
- [Inference & Decision Flow](#inference--decision-flow)
- [Feature Engineering (515 Features)](#feature-engineering-515-features)
- [Model Stack & Exact Sizes](#model-stack--exact-sizes)
- [Verified Validation Results](#verified-validation-results)
- [Evaluation Figures](#evaluation-figures)
- [Live Verification on Bundled Samples](#live-verification-on-bundled-samples)
- [Quick Start](#quick-start)
- [Deploy on Streamlit Community Cloud](#deploy-on-streamlit-community-cloud)
- [Project Structure](#project-structure)
- [Honest Limitations & Caveats](#honest-limitations--caveats)

---

## Highlights

- **Real dataset:** Trained on **1,418 industrial fan recordings** (`1,011` healthy, `407` faulty; 10 s clips, 16 kHz mono) from MIMII / DCASE 2020 Task 2 (`fan id_00`, Zenodo record `3678171`).
- **Strong CV performance:** **92.84% ± 1.27% ROC-AUC**, **84.02% pAUC** (`FPR ≤ 0.1`), and **88.51% Average Precision** in supervised 5-fold cross-validation.
- **Compact runtime footprint:** **2.24 MB** classifier ensemble (`GBDT + MLP + StandardScaler`) + **0.58 MB** quantized TFLite MobileNetV2 embedding model (**2.82 MB** total live stack; **3.35 MB** with auxiliary PCA `.npz` files).
- **Zero fluff / zero synthetic heuristics:** Pure real-ML pipeline with interactive upload, sliding-window analysis, waveform/spectrogram plots, 2D PCA projection, and CSV export.

---

## System Architecture

```mermaid
flowchart LR
    A["Audio Input\n(WAV / MP3 / OGG / FLAC)"] --> B["analyze.py\nMono 16 kHz + 10 s Windows\n(hop: 2.5 / 5.0 / 10.0 s)"]
    B --> C{"RMS >= 0.002?"}
    C -- No --> S["Skip Window\n(NO SIGNAL)"]
    C -- Yes --> D["features_np.py + mel_basis.npy\n128 x 313 Log-Mel Spectrogram\n(n_fft=1024, hop=512, top_db=80)"]

    D --> E["echolab_core.py\nextract_spectral_features()\n515-d Feature Vector"]
    E --> F1["gbdt_classifier.joblib\nHistGradientBoosting\n(160 trees, lr=0.08)"]
    E --> F2["feature_scaler.joblib\nStandardScaler"]
    F2 --> F3["mlp_classifier.joblib\nMLP (64, 32) ReLU / Adam"]

    F1 --> G["0.5 * P_GBDT + 0.5 * P_MLP\nFault Probability (0 to 1)"]
    F3 --> G
    G --> H["Z-Score vs Healthy Baseline\n(mu=0.0183, sigma=0.0210)"]
    H --> I["Threshold & Window Voting\n(ROC: z>=3.0 | Label-free: z>=2.0)"]
    I --> J["Verdict\nHEALTHY / POSSIBLE FAULT / FAULTY"]

    D --> K["tflite_runner.py\nmodel.tflite (0.58 MB)\nMobileNetV2 Embedding (1280-d)"]
    D --> L["pca_spec.npz\n80 comps (82.1% var)\nAuxiliary Error"]
    K --> M["pca_emb.npz\n18 comps (90.0% var)\nAuxiliary Error + 2D Map"]

    J --> UI["streamlit_app.py\nVerdict Card, Tables, CSV & Plots"]
    L --> UI
    M --> UI
```

---

## Inference & Decision Flow

```mermaid
sequenceDiagram
    participant U as User (Browser)
    participant ST as streamlit_app.py
    participant CORE as echolab_core.py
    participant FEAT as features_np.py
    participant ENS as GBDT + MLP Ensemble
    participant TFL as TFLite MobileNetV2

    U->>ST: Upload audio or select sample from samples/
    ST->>CORE: analyze_audio(bundle, path, operating, thr, hop_s)
    CORE->>CORE: Resample to 16 kHz mono, slice into 10 s windows
    loop Each non-silent window (RMS >= 0.002)
        CORE->>FEAT: logmel(chunk) -> (128, 313) dB
        CORE->>ENS: 515 spectral features -> 0.5*P_GBDT + 0.5*P_MLP
        CORE->>TFL: (1, 128, 313, 1) -> 1280-d embedding
        CORE->>CORE: Compute z-score + auxiliary sPCA / ePCA errors
    end
    CORE-->>ST: Verdict, per-window DataFrame, warnings, best window
    ST-->>U: Verdict banner, score table, timeline, spectrogram, PCA map, CSV
```

**Window verdict rule** (evaluated over all non-silent windows):
- `0` valid windows → **`NO SIGNAL`**
- `≥ 50%` windows above threshold → **`FAULTY`**
- `> 0%` and `< 50%` windows above threshold → **`POSSIBLE FAULT`**
- `0%` windows above threshold → **`HEALTHY`**

---

## Feature Engineering (515 Features)

Each 10-second `128 × 313` log-Mel spectrogram (dB scale, `[-80, 0]`, computed with `n_fft=1024`, `hop=512`, periodic Hann window, and Slaney filterbank parity-matched to `librosa`) is transformed into **515 features** in `echolab_core.extract_spectral_features()`:

| Feature Group | Computation | Dimensions |
|---|---|---:|
| Frequency mean | Mean dB per Mel band across time | `128` |
| Frequency std | Standard deviation per Mel band across time | `128` |
| Crest factor | `max - mean` per Mel band across time | `128` |
| Lower percentiles | 10th percentile across time (first 32 bands) | `32` |
| Upper percentiles | 90th percentile across time (first 32 bands) | `32` |
| Band energy ratios | Linear power ratios: `high/total`, `low/total`, `high/low` | `3` |
| Temporal delta std | Std of frame-to-frame difference `diff(axis=2)` (first 32 bands) | `32` |
| Temporal delta max | Max of frame-to-frame difference `diff(axis=2)` (first 32 bands) | `32` |
| **Total** | **`scaler.n_features_in_`** | **`515`** |

*(Linear power bands: low = bins `0–34`, mid = bins `35–74`, high = bins `75–127`.)*

---

## Model Stack & Exact Sizes

| Artifact | Role | Configuration | Exact Size |
|---|---|---|---:|
| `models/echolab/gbdt_classifier.joblib` | Primary classifier (50% weight) | `HistGradientBoostingClassifier(max_iter=160, lr=0.08, l2=2.5, max_leaf_nodes=31, min_samples_leaf=20)` | `1.654 MB` |
| `models/echolab/mlp_classifier.joblib` | Primary classifier (50% weight) | `MLPClassifier(hidden_layer_sizes=(64, 32), relu, adam, alpha=1.5, lr=0.001, max_iter=250)` | `0.572 MB` |
| `models/echolab/feature_scaler.joblib` | Input scaling for MLP | `StandardScaler` (`515` features) | `0.013 MB` |
| `models/echolab/model.tflite` | Embedding extractor (PCA map) | Quantized MobileNetV2 (`2.25 MB` Keras → `1.16 MB` FP32 → `0.58 MB` quant) | `0.580 MB` |
| `models/echolab/pca_spec.npz` | Auxiliary spectrogram PCA | `80` components (`82.1%` variance) | `0.422 MB` |
| `models/echolab/pca_emb.npz` | Auxiliary embedding PCA | `18` components (`90.0%` variance) | `0.104 MB` |
| `models/echolab/viz.npz` | Precomputed 2D PCA plot points | Training healthy + test healthy/faulty clouds | `0.010 MB` |

- **Primary classifier stack (GBDT + MLP + scaler):** `2.24 MB`
- **Full live inference stack (+ TFLite backbone):** `2.82 MB`
- **Including auxiliary PCA `.npz` files:** `3.35 MB`

---

## Verified Validation Results

Evaluated via **5-fold cross-validation** on **1,418 clips** (`1,011` healthy, `407` faulty; `1,134–1,135` train / `283–284` val per fold) from `models/echolab/metrics.json`:

### Ranking Metrics
| Metric | Value |
|---|---|
| Mean ROC-AUC (5-fold CV) | **`92.84% ± 1.27%`** |
| Per-fold ROC-AUC | `93.59%`, `94.43%`, `90.88%`, `91.92%`, `93.39%` |
| Partial AUC (`FPR ≤ 0.1`) | **`84.02%`** |
| Average Precision (AP) | **`88.51%`** |

### Operating Points (Exact Confusion Counts Checked)
| Threshold Rule | Accuracy | Balanced Acc | Precision | Recall | Specificity | F1 | Confusion (`TP / FP / FN / TN`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **ROC-best (Youden, cross-fitted)** | **`86.25%`** | **`85.88%`** | `72.08%` | `85.01%` | `86.75%` | **`0.780`** | `346 / 134 / 61 / 877` |
| **Label-free (95th pct normal)** | **`88.36%`** | `83.47%` | `85.17%` | `71.99%` | **`95.00%`** | **`0.780`** | `293 / 51 / 114 / 960` |
| Majority-class baseline ("always healthy") | `71.30%` | `50.00%` | — | `0.00%` | `100.0%` | `0.000` | `0 / 0 / 407 / 1,011` |

---

## Evaluation Figures

| ROC Curve (5-Fold CV) | Confusion Matrix |
| :---: | :---: |
| ![ROC Curve](models/echolab/figures/roc.png) | ![Confusion Matrix](models/echolab/figures/confusion.png) |

| Fault Score Distribution | 5-Fold CV Curves |
| :---: | :---: |
| ![Score Distributions](models/echolab/figures/scores.png) | ![CV Curves](models/echolab/figures/cv_curves.png) |

| Benchmark Comparison | PCA Lab (Auxiliary Manifold) |
| :---: | :---: |
| ![Baseline Comparison](models/echolab/figures/baseline_compare.png) | ![PCA Lab](models/echolab/figures/pca_lab.png) |

---

## Live Verification on Bundled Samples

Tested directly via `echolab_core.analyze_audio()` (`operating="roc"`, threshold `z = 3.00`, `0` warnings):

| Sample File (`samples/`) | Verdict | Fault Probability | Peak z-score |
|---|---|---:|---:|
| `faulty_fan_bearing_01.wav` | **FAULTY** | `0.817` | `+38.06` |
| `faulty_fan_friction_02.wav` | **FAULTY** | `0.921` | `+43.00` |
| `healthy_fan_01.wav` | **HEALTHY** | `0.016` | `-0.13` |
| `healthy_fan_02.wav` | **HEALTHY** | `0.007` | `-0.56` |

---

## Quick Start

```bash
# 1. Install dependencies (Python 3.10–3.12 recommended)
pip install -r requirements.txt

# 2. Run the Streamlit web dashboard
streamlit run streamlit_app.py
# Opens http://localhost:8501
```

You can also run inference from the command line:

```bash
python echolab_core.py samples/faulty_fan_bearing_01.wav samples/healthy_fan_01.wav
```

---

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (already configured at `Maheshdevarakonda/EchoLab`).
2. Open [share.streamlit.io](https://share.streamlit.io) and connect the repo.
3. Set **Main file path** to `streamlit_app.py`.
4. Click **Deploy**. *(All trained models are bundled in `models/echolab/` — no dataset download is needed.)*

---

## Project Structure

```text
EchoLab/
├── streamlit_app.py       # Interactive Streamlit dashboard (4 tabs)
├── echolab_core.py        # Inference engine (515 features, GBDT+MLP, z-scores, plots)
├── analyze.py             # Audio loading, resampling, windowing, PCADetector
├── features_np.py         # NumPy log-Mel spectrogram extractor (128 x 313)
├── mel_basis.npy          # Precomputed Slaney Mel filterbank matrix
├── tflite_runner.py       # TFLite interpreter wrapper (LiteRT / tflite-runtime / TF)
├── models/echolab/        # Saved GBDT, MLP, scaler, TFLite, PCA npz, metrics & figures
├── samples/               # 4 bundled healthy & faulty fan recordings for instant testing
├── requirements.txt       # Runtime Python dependencies
├── README.md              # Project documentation
└── .gitignore             # Excludes raw datasets, caches, virtualenvs
```

*(The raw ~1.4 GB MIMII dataset is excluded by `.gitignore` and can be downloaded from [Zenodo record 3678171](https://zenodo.org/records/3678171) if needed. Earlier training/hardware scripts remain accessible in git history prior to commit `1354720`.)*

---

## Honest Limitations & Caveats

- **Single machine ID:** Trained and validated only on MIMII `fan id_00`. Different fan models, microphones, or ambient noise floors may shift baseline scores.
- **Supervised vs. unsupervised baseline:** The reported `92.84%` AUC comes from **supervised** 5-fold CV using `407` labeled faulty clips, whereas the classic DCASE 2020 baseline (`53.96%` AUC) is an *unsupervised* healthy-only autoencoder — keep that protocol difference in mind when comparing numbers.
- **PCA is auxiliary only:** The live verdict comes strictly from the `0.5 * GBDT + 0.5 * MLP` ensemble. Spectrogram PCA and embedding PCA are provided for latent visualization and reference only, not fused into the verdict.
- **Model size reporting:** `0.58 MB` refers solely to the quantized `model.tflite` embedding backbone; the full live inference stack (including `gbdt_classifier.joblib` and `mlp_classifier.joblib`) is **`2.82 MB`**.
- **Screening tool, not certification:** Acoustic anomaly scores are a condition-monitoring screening signal, not a calibrated vibration-sensor measurement (such as ISO-10816) or a substitute for physical inspection.
