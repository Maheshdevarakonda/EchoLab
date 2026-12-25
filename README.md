# EchoLab: Fan Anomaly Detection (Streamlit)

Lean Streamlit web app for detecting faulty industrial fans from sound (MIMII Fan `id_00`).

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py   # opens http://localhost:8501
```

## Deploy on Streamlit Community Cloud

Connect this repository at https://share.streamlit.io and set the main file path to `streamlit_app.py`.

## Model & measured results

- **Primary classifier:** `0.5 * HistGradientBoosting (GBDT) + 0.5 * MLP` on log-Mel spectral features (`128 x 313`, 10 s windows at 16 kHz).
- **Auxiliary visualization:** quantized TFLite MobileNetV2 (`0.58 MB`) embeddings projected with PCA (`pca_emb.npz`, `pca_spec.npz`).
- **5-fold cross-validation (`models/echolab/metrics.json`):** `92.84% ± 1.27%` AUC, `84.02%` pAUC (`FPR <= 0.1`), `86.25%` ROC-best accuracy (`85.88%` balanced, `F1 0.780`), `88.36%` label-free accuracy (`95%` specificity).

## Repository structure

| Path | Purpose |
|---|---|
| `streamlit_app.py` | Streamlit web dashboard |
| `echolab_core.py` | Inference engine (features, GBDT+MLP ensemble, z-scores, plots) |
| `analyze.py` | Audio loading, resampling, windowing, and `PCADetector` |
| `features_np.py`, `mel_basis.npy` | Log-Mel spectrogram extraction (`128 x 313`) |
| `tflite_runner.py` | TFLite interpreter wrapper (for embedding extraction) |
| `models/echolab/` | Trained classifiers, scaler, PCA files, TFLite model, metrics, figures |
| `samples/` | 4 bundled healthy/faulty fan recordings for instant testing |
| `requirements.txt` | Runtime Python dependencies |
