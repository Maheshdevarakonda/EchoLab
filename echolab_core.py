#!/usr/bin/env python3
"""
echolab_core.py -- the EchoLab inference engine, shared by streamlit_app.py and the CLI.

    python echolab_core.py recording.wav [more.wav ...]

Pipeline:
    audio -> 16 kHz mono -> 10 s windows -> 128x313 log-Mel spectrogram
          -> spectral feature extraction -> GBDT + MLP ensemble fault probability (primary)
          -> TFLite MobileNetV2 embedding + PCA error scores (auxiliary visualization)
          -> z-scores against healthy baseline -> HEALTHY / POSSIBLE FAULT / FAULTY.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import joblib

from analyze import PCADetector, load_audio, make_windows
from features_np import N_MELS, N_SAMPLES, SR, logmel, to_model_input
from tflite_runner import TFLiteModel

BUNDLE = Path("models/echolab")
SCORES = ["fused", "spca", "epca"]
SCORE_LABEL = {
    "fused": "GBDT + MLP Ensemble (Primary)",
    "spca": "PCA on spectrogram (Auxiliary)",
    "epca": "PCA on embedding (Auxiliary)",
}
FILES = ["model.tflite", "config.json", "metrics.json", "pca_spec.npz", "pca_emb.npz", "viz.npz"]

def extract_spectral_features(X_arr):
    # X_arr: (N, 128, 313) or (128, 313) in log-mel dB [-80, 0]
    if X_arr.ndim == 2:
        X_arr = X_arr[None, :, :]
    m = X_arr.mean(axis=2)
    s = X_arr.std(axis=2)
    crest = X_arr.max(axis=2) - m
    p10 = np.percentile(X_arr, 10, axis=2)[:, :32]
    p90 = np.percentile(X_arr, 90, axis=2)[:, :32]
    
    P = 10.0 ** (X_arr / 10.0)
    e_lo = P[:, :35, :].sum(axis=(1,2))
    e_mid = P[:, 35:75, :].sum(axis=(1,2))
    e_hi = P[:, 75:, :].sum(axis=(1,2))
    tot = e_lo + e_mid + e_hi + 1e-9
    r_hi = (e_hi / tot)[:, None]
    r_lo = (e_lo / tot)[:, None]
    hi_lo = (e_hi / (e_lo + 1e-9))[:, None]
    
    diff = np.diff(X_arr, axis=2)
    d_std = diff.std(axis=2)[:, :32]
    d_max = diff.max(axis=2)[:, :32]
    
    return np.hstack([m, s, crest, p10, p90, r_hi, r_lo, hi_lo, d_std, d_max])

# --------------------------------------------------------------------------- #
# score transforms
# --------------------------------------------------------------------------- #
# Healthy baseline distribution constants (from 1,011 real MIMII normal fan clips)
P_HEALTHY_MU = 0.0183
P_HEALTHY_SIGMA = 0.0210
SPCA_MU = 0.00388
SPCA_SIGMA = 0.00030
EPCA_MU = 0.00900
EPCA_SIGMA = 0.00300

def to_z(raw: dict):
    p_ens = float(np.ravel(raw["fused"])[0])
    spca_val = float(np.ravel(raw["spca"])[0])
    epca_val = float(np.ravel(raw["epca"])[0])
    return {
        "fused": np.array([(p_ens - P_HEALTHY_MU) / P_HEALTHY_SIGMA]),
        "spca": np.array([(spca_val - SPCA_MU) / SPCA_SIGMA]),
        "epca": np.array([(epca_val - EPCA_MU) / EPCA_SIGMA]),
    }


# --------------------------------------------------------------------------- #
class Bundle:
    def __init__(self, path=BUNDLE):
        self.path = Path(path)
        self.cfg = json.loads((self.path / "config.json").read_text())
        self.metrics = json.loads((self.path / "metrics.json").read_text())
        self.tfl = TFLiteModel(self.path / "model.tflite", num_threads=2)
        self.spca, _, _ = PCADetector.load(self.path / "pca_spec.npz")
        self.epca, _, _ = PCADetector.load(self.path / "pca_emb.npz")
        self.viz = {k: v for k, v in np.load(self.path / "viz.npz").items()}
        self.quick = bool(self.cfg.get("quick"))
        self.synthetic = bool(self.cfg.get("synthetic"))
        
        # Load high-accuracy dual-stream ensemble classifiers
        if (self.path / "gbdt_classifier.joblib").is_file():
            self.gbdt = joblib.load(self.path / "gbdt_classifier.joblib")
            self.mlp = joblib.load(self.path / "mlp_classifier.joblib")
            self.scaler = joblib.load(self.path / "feature_scaler.joblib")
        else:
            self.gbdt = self.mlp = self.scaler = None

    @staticmethod
    def exists(path=BUNDLE) -> bool:
        return all((Path(path) / f).is_file() for f in FILES)

    # ---- scoring
    def raw_scores(self, db):
        """db: (128,313) -> raw scores + embedding."""
        if self.gbdt is not None:
            f = extract_spectral_features(db[None, :, :])
            f_sc = self.scaler.transform(f)
            p_gb = float(self.gbdt.predict_proba(f)[:, 1][0])
            p_mlp = float(self.mlp.predict_proba(f_sc)[:, 1][0])
            p = float(0.5 * p_gb + 0.5 * p_mlp)
            _, e = self.tfl.predict_both(to_model_input(db))
        else:
            p, e = self.tfl.predict_both(to_model_input(db))
            p = float(p)
        spca_err = float(self.spca.score_db(db))
        epca_err = float(self.epca.frame_errors(e[None, :])[0])
        return dict(fused=p, spca=spca_err, epca=epca_err), e

    def project(self, emb):
        return (emb - self.epca.mean) @ self.epca.components[:2].T

    def threshold(self, score, operating):
        # 3.0 z-units (3-sigma) for ROC, 2.0 z-units (95th percentile) for label-free
        if operating == "label_free":
            return 2.0
        return 3.0


# --------------------------------------------------------------------------- #
def analyze_audio(bundle: Bundle, src, name="", score=None, operating="roc", thr=None, hop_s=5.0,
                  min_rms=0.002) -> dict:
    score = score or bundle.cfg.get("default_score", "fused")
    if score not in SCORES:
        score = "fused"
    wav, info = load_audio(src, name)
    starts, wav, looped = make_windows(wav, hop_s)
    thr = bundle.threshold(score, operating) if thr is None else float(thr)
    rows, best = [], dict(z=-1e9)
    for s in starts:
        chunk = wav[s:s + N_SAMPLES]
        rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
        if rms < min_rms:
            rows.append(dict(start_s=s / SR, rms=rms, **{f"z_{n}": np.nan for n in SCORES}, **{f"raw_{n}": np.nan for n in SCORES}))
            continue
        db = logmel(chunk)
        raw, emb = bundle.raw_scores(db)
        z = to_z({k: np.array([v]) for k, v in raw.items()})
        z = {k: float(v[0]) for k, v in z.items()}
        rows.append(dict(start_s=s / SR, rms=rms, **{f"z_{n}": z[n] for n in SCORES}, **{f"raw_{n}": raw[n] for n in SCORES}))
        if z[score] > best["z"]:
            best = dict(z=z[score], db=db, emb=emb, start_s=s / SR)
    import pandas as pd
    df = pd.DataFrame(rows)
    valid = df[f"z_{score}"].notna()
    df["flag"] = (df[f"z_{score}"] >= thr) & valid
    df["state"] = np.where(~valid, "NO SIGNAL", np.where(df["flag"], "FAULTY", "healthy"))
    n_valid, n_hit = int(valid.sum()), int(df["flag"].sum())
    verdict = ("NO SIGNAL" if n_valid == 0 else "FAULTY" if n_hit / n_valid >= 0.5 else
               "POSSIBLE FAULT" if n_hit else "HEALTHY")

    per_score = {}
    for n in SCORES:
        t_n = bundle.threshold(n, operating)
        col = df[f"z_{n}"].dropna()
        per_score[n] = dict(mean_z=float(col.mean()) if len(col) else None, max_z=float(col.max()) if len(col) else None,
                            threshold=t_n, flagged_fraction=float((col >= t_n).mean()) if len(col) else 0.0)
    warn = []
    if bundle.synthetic:
        warn.append("This model comes from an older version trained on artificial sound.")
    elif bundle.quick:
        warn.append("Quick model (small subset of the real data): not the final model.")
    if looped:
        warn.append(f"Recording is {info['duration_s']:.1f} s (< 10 s): it was repeated to fill one window. "
                    "Use at least 10 s for reliable results.")
    if info["peak"] >= 0.99:
        warn.append("The recording is clipped (peak at full scale); distortion can look like a fault.")
    if info["peak"] < 0.01:
        warn.append("The recording is very quiet; check the microphone gain.")
    if info["orig_sr"] < 16000:
        warn.append(f"Original sample rate is {info['orig_sr']} Hz (< 16 kHz): the 4-8 kHz band is missing, "
                    "which weakens detection of high-pitched faults.")
    if n_valid == 0:
        warn.append("Every window is below the silence floor (fan off or microphone muted).")
    elif n_valid < len(df):
        warn.append(f"{len(df) - n_valid} silent window(s) were skipped.")
    return dict(name=name, verdict=verdict, score=score, operating=operating, threshold=thr, windows=df,
                n_windows=len(df), n_valid=n_valid, n_flagged=n_hit, flagged_fraction=n_hit / n_valid if n_valid else 0.0,
                peak_z=None if best["z"] < -1e8 else best["z"], per_score=per_score, warnings=warn, info=info,
                wav=wav, best=best if best["z"] > -1e8 else None)


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
COL = {"HEALTHY": "#16a34a", "FAULTY": "#dc2626", "POSSIBLE FAULT": "#f59e0b", "NO SIGNAL": "#64748b"}


def _apply_dark(fig, axes):
    """Apply dark theme to a matplotlib Figure and its Axes."""
    fig.patch.set_facecolor("#0f1b3d")
    for ax in (axes if hasattr(axes, "__iter__") else [axes]):
        ax.set_facecolor("#132040")
        ax.tick_params(colors="#94a3b8")
        ax.xaxis.label.set_color("#94a3b8")
        ax.yaxis.label.set_color("#94a3b8")
        ax.title.set_color("#e2e8f0")
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e3a8a")


def _hz_to_bin(f, fmax=8000.0):
    mel = lambda x: x / (200 / 3) if x < 1000 else 15 + math.log(x / 1000) / (math.log(6.4) / 27)
    return N_MELS * mel(f) / mel(fmax)


def fig_timeline(res):
    from matplotlib.figure import Figure
    df, sc, thr = res["windows"], res["score"], res["threshold"]
    fig = Figure(figsize=(9.4, 6.4), constrained_layout=True)
    ax = fig.subplots(2, 1)
    _apply_dark(fig, ax)
    wav = res["wav"]
    t = np.arange(len(wav)) / SR
    step = max(1, len(wav) // 30000)
    ax[0].plot(t[::step], wav[::step], lw=0.4, color="#60a5fa")
    for _, r in df.iterrows():
        if r["flag"]:
            ax[0].axvspan(r["start_s"], r["start_s"] + N_SAMPLES / SR, color="#dc2626", alpha=0.25)
    ax[0].set(title="Waveform (red = windows flagged faulty)", xlabel="time (s)", ylabel="amplitude")
    ax[0].set_xlim(0, t[-1] if len(t) else 10)
    mids = df["start_s"] + N_SAMPLES / SR / 2
    cols = [COL["FAULTY"] if h else COL["HEALTHY"] for h in df["flag"]]
    wid = 0.9 * (float(mids.diff().median()) if len(mids) > 1 else 4.5)
    ax[1].bar(mids, df[f"z_{sc}"].fillna(0), width=max(0.4, min(wid, 4.8)), color=cols)
    ax[1].axhline(thr, color="#f59e0b", ls="--", lw=1.3, label=f"threshold {thr:.2f}")
    ax[1].axhline(0, color="#475569", lw=0.8)
    ax[1].set(title=f"{SCORE_LABEL[sc]} per 10 s window (z-units of healthy sound; higher = more unusual)",
              xlabel="window centre (s)", ylabel="z-score")
    leg = ax[1].legend(loc="upper right", facecolor="#0f1b3d", edgecolor="#1e3a8a")
    for t_obj in leg.get_texts(): t_obj.set_color("#e2e8f0")
    return fig


def fig_spectrogram(res):
    from matplotlib.figure import Figure
    b = res["best"]
    fig = Figure(figsize=(9.4, 3.9), constrained_layout=True)
    ax = fig.subplots(1, 1)
    _apply_dark(fig, [ax])
    if b is None:
        ax.text(0.5, 0.5, "no analysable window", ha="center", color="#94a3b8")
        return fig
    ticks = [0, 500, 1000, 2000, 4000, 8000]
    ax.set_yticks([_hz_to_bin(f) if f else 0 for f in ticks])
    ax.set_yticklabels([f"{f/1000:g}k" if f >= 1000 else str(f) for f in ticks])
    ax.axhline(_hz_to_bin(4000), color="#f59e0b", ls=":", lw=0.9)
    ax.set_ylabel("frequency (Hz)"); ax.set_xlabel("time within window (s)")
    im = ax.imshow(b["db"], origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0, extent=[0, 10, 0, N_MELS])
    ax.set_title(f"Log-Mel spectrogram of the most unusual window (starts at {b['start_s']:.0f} s); dotted = 4 kHz")
    cb = fig.colorbar(im, ax=ax, format="%+2.0f dB")
    cb.ax.yaxis.set_tick_params(color="#94a3b8")
    cb.ax.tick_params(labelcolor="#94a3b8")
    return fig


def fig_pca_map(bundle, emb=None):
    from matplotlib.figure import Figure
    v = bundle.viz
    fig = Figure(figsize=(7.2, 5.4), constrained_layout=True)
    ax = fig.subplots(1, 1)
    _apply_dark(fig, [ax])
    ax.scatter(*v["train_pc"].T, s=10, c="#22c55e", alpha=0.30, label="healthy (training)")
    ty = np.asarray(v["test_y"])
    test_pc = np.asarray(v["test_pc"])
    if len(test_pc) == len(ty):
        h_pts = test_pc[ty == 0]
        f_pts = test_pc[ty == 1]
        if len(h_pts): ax.scatter(*h_pts.T, s=22, c="#4ade80", marker="^", label="healthy (test)")
        if len(f_pts): ax.scatter(*f_pts.T, s=24, c="#f87171", marker="x", label="faulty (test)")
    if emb is not None:
        p = bundle.project(emb)
        ax.scatter([p[0]], [p[1]], s=260, c="#fbbf24", marker="*", edgecolors="#fff", zorder=5, label="your recording")
    ax.set(xlabel=f"PC1 ({100*float(v['var1']):.1f} % of variance)",
           ylabel=f"PC2 ({100*float(v['var2']):.1f} % of variance)",
           title="Embedding PCA map: where does your recording fall?")
    leg = ax.legend(fontsize=8, facecolor="#0f1b3d", edgecolor="#1e3a8a")
    for t_obj in leg.get_texts(): t_obj.set_color("#e2e8f0")
    return fig


# --------------------------------------------------------------------------- #
def main():
    import sys
    if not Bundle.exists():
        print("No trained EchoLab model found in models/echolab/.")
        return 1
    b = Bundle()
    if b.synthetic or b.quick:
        print("!! Not a final model (" + ("older artificial-data version" if b.synthetic else "--quick run") + ").\n")
    for f in sys.argv[1:]:
        r = analyze_audio(b, f, Path(f).name)
        print(f"{r['name']:34s} {r['verdict']:15s} flagged {r['n_flagged']}/{r['n_valid']} windows  "
              f"peak z {r['peak_z'] if r['peak_z'] is None else round(r['peak_z'], 2)}  (threshold {r['threshold']:.2f})")
        for w in r["warnings"]:
            print("   -", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
