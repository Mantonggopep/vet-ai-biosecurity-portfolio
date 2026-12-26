"""
Project 2: Precision Livestock Bioacoustics & Biological Morphology Computer Vision
Author: Guse Mantong Gopep, DVM, MSc

Data provenance:
  - Both datasets are clearly labeled SYNTHETIC benchmarks (fixed seed=42) built to
    demonstrate reproducible librosa acoustic feature extraction and OpenCV morphological
    image-classification pipelines relevant to precision livestock farming and aquaculture
    microscopy (e.g., Imaging FlowCytobot / cytology screening).
"""
import json
import os
import numpy as np
import cv2
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

NAVY = "#1F3864"
TEAL = "#1B7F79"
CORAL = "#C84B31"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E0",
    "axes.linewidth": 0.9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.facecolor": "white",
})


# ---------------------------------------------------------------------------
# PART A: Synthetic Livestock Vocalization Bioacoustics (librosa + ML)
# ---------------------------------------------------------------------------
SR = 16000
DUR = 1.5
T = np.linspace(0, DUR, int(SR * DUR), endpoint=False)
AUDIO_CLASSES = ["Calm Baseline", "Respiratory Cough", "Distress Call"]


def make_audio_sample(cls_idx, rng):
    noise = rng.normal(0, 0.035, len(T))
    if cls_idx == 0:
        # Low-frequency gentle grunting / ambient farm hum
        f0 = rng.uniform(110, 210)
        env = 0.4 + 0.3 * np.sin(2 * np.pi * rng.uniform(1.2, 2.5) * T + rng.uniform(0, 2 * np.pi))
        sig = 0.22 * env * (np.sin(2 * np.pi * f0 * T) + 0.45 * np.sin(2 * np.pi * 2 * f0 * T))
        y = sig + noise
    elif cls_idx == 1:
        # 2-4 short broadband impulsive cough bursts with resonant mid-high decay
        y = noise.copy()
        n_bursts = rng.integers(2, 5)
        centers = rng.uniform(0.18, DUR - 0.18, n_bursts)
        for c in centers:
            burst_len = rng.uniform(0.045, 0.095)
            dt = T - c
            env = np.where((dt >= 0) & (dt <= burst_len), np.exp(-dt / (burst_len * 0.35)), 0.0)
            burst_noise = rng.normal(0, 0.65, len(T))
            fc = rng.uniform(900, 2200)
            tone = 0.45 * np.sin(2 * np.pi * fc * T) + 0.25 * np.sin(2 * np.pi * (fc * 1.4) * T)
            y += env * (0.65 * burst_noise + tone)
    else:
        # High-pitched harmonic distress vocalization with frequency sweep + vibrato
        f_start = rng.uniform(950, 1450)
        f_sweep = rng.uniform(550, 950)
        phase = 2 * np.pi * (f_start * T + 0.5 * (f_sweep / DUR) * T ** 2)
        vibrato = 0.35 * np.sin(2 * np.pi * rng.uniform(12, 20) * T)
        env = np.sin(np.pi * np.clip(T / DUR, 0, 1)) ** 0.7
        sig = env * (
            0.40 * np.sin(phase + vibrato)
            + 0.28 * np.sin(2 * phase + vibrato)
            + 0.18 * np.sin(3 * phase)
        )
        y = sig + rng.normal(0, 0.06, len(T))
    # Peak normalize mildly with small gain variation
    max_abs = np.max(np.abs(y)) + 1e-8
    return (y / max_abs * rng.uniform(0.65, 0.95)).astype(np.float32)


def extract_audio_features(y, sr=SR):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)
    feats = np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1),
        [centroid.mean(), centroid.std(), rolloff.mean(), rolloff.std(),
         bandwidth.mean(), bandwidth.std(), zcr.mean(), zcr.std(),
         rms.mean(), rms.std()]
    ])
    return feats


rng_a = np.random.default_rng(42)
X_audio, y_audio, rep_audio = [], [], {}
for cls_idx in range(3):
    for k in range(60):
        clip = make_audio_sample(cls_idx, rng_a)
        if k == 0:
            rep_audio[cls_idx] = clip
        X_audio.append(extract_audio_features(clip, SR))
        y_audio.append(cls_idx)

X_audio = np.asarray(X_audio, dtype=np.float64)
y_audio = np.asarray(y_audio, dtype=int)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
audio_models = {
    "RBF SVM": Pipeline([("scaler", StandardScaler()), ("clf", SVC(C=2.0, kernel="rbf", random_state=42))]),
    "Random Forest": RandomForestClassifier(n_estimators=220, random_state=42, n_jobs=-1),
}
audio_results = {}
svm_preds = None
for name, model in audio_models.items():
    preds = cross_val_predict(model, X_audio, y_audio, cv=cv)
    acc = accuracy_score(y_audio, preds)
    f1 = f1_score(y_audio, preds, average="macro")
    audio_results[name] = {"accuracy": round(float(acc), 4), "macro_f1": round(float(f1), 4)}
    if name == "RBF SVM":
        svm_preds = preds

# Plot 3 Mel-spectrograms + Confusion Matrix
fig = plt.figure(figsize=(12.8, 4.4), constrained_layout=True)
gs = fig.add_gridspec(1, 4, width_ratios=[1.05, 1.05, 1.05, 1.15])

for c_idx in range(3):
    ax = fig.add_subplot(gs[0, c_idx])
    S = librosa.feature.melspectrogram(y=rep_audio[c_idx], sr=SR, n_mels=64, fmax=8000)
    S_db = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_db, sr=SR, x_axis="time", y_axis="mel", fmax=8000, ax=ax, cmap="magma")
    ax.set_title(AUDIO_CLASSES[c_idx])
    if c_idx > 0:
        ax.set_ylabel("")
    ax.set_xlabel("Time (s)")

ax_cm = fig.add_subplot(gs[0, 3])
cm_a = confusion_matrix(y_audio, svm_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_a, display_labels=["Calm", "Cough", "Distress"])
disp.plot(ax=ax_cm, cmap="Blues", colorbar=False, values_format="d")
ax_cm.set_title(f"5-Fold CV Confusion Matrix\n(RBF SVM Acc = {audio_results['RBF SVM']['accuracy']*100:.1f}%)")
ax_cm.set_xlabel("Predicted Class")
ax_cm.set_ylabel("True Class")

fig.suptitle(
    "Livestock Bioacoustics Pipeline (Synthetic Benchmark, n = 180 Clips, librosa MFCC + Spectral Features)",
    fontsize=12.0, fontweight="bold", color=NAVY
)
audio_fig_path = os.path.join(FIG_DIR, "bioacoustics_spectrogram_eval.png")
fig.savefig(audio_fig_path, dpi=180, bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------------------
# PART B: Synthetic Biological / Phytoplankton Morphology Computer Vision
# ---------------------------------------------------------------------------
IMG_SIZE = 96
CV_CLASSES = ["Unicellular Spherical", "Filamentous Chain", "Colonial Cluster"]


def make_morphology_image(cls_idx, rng):
    img = np.full((IMG_SIZE, IMG_SIZE), rng.uniform(18, 30), dtype=np.float32)
    cx, cy = IMG_SIZE // 2 + rng.integers(-6, 7), IMG_SIZE // 2 + rng.integers(-6, 7)

    if cls_idx == 0:
        # Single spherical/elliptical cell
        rx = int(rng.integers(14, 23))
        ry = int(np.clip(rx * rng.uniform(0.78, 1.18), 11, 26))
        angle = float(rng.uniform(0, 180))
        cv2.ellipse(img, (int(cx), int(cy)), (rx, ry), angle, 0, 360, float(rng.uniform(180, 235)), -1)
        # subtle internal organelle texture
        cv2.circle(img, (int(cx + rng.integers(-4, 5)), int(cy + rng.integers(-4, 5))), max(4, rx // 3),
                   float(rng.uniform(135, 175)), -1)
    elif cls_idx == 1:
        # Elongated curved or straight filamentous chain
        length = rng.uniform(50, 74)
        angle = rng.uniform(0, np.pi)
        thick = int(rng.integers(4, 8))
        pts = []
        n_seg = 12
        curve = rng.uniform(-9, 9)
        for s in np.linspace(-0.5, 0.5, n_seg):
            dx = s * length * np.cos(angle) - curve * (1 - 4 * s ** 2) * np.sin(angle)
            dy = s * length * np.sin(angle) + curve * (1 - 4 * s ** 2) * np.cos(angle)
            pts.append([int(np.clip(cx + dx, 6, IMG_SIZE - 7)), int(np.clip(cy + dy, 6, IMG_SIZE - 7))])
        pts = np.array(pts, dtype=np.int32)
        cv2.polylines(img, [pts], False, float(rng.uniform(185, 235)), thickness=thick)
    else:
        # Multi-cell colonial cluster (5-8 overlapping smaller sub-cells)
        n_cells = int(rng.integers(5, 9))
        for _ in range(n_cells):
            ox = int(np.clip(cx + rng.normal(0, 12), 14, IMG_SIZE - 15))
            oy = int(np.clip(cy + rng.normal(0, 12), 14, IMG_SIZE - 15))
            r = int(rng.integers(7, 12))
            cv2.circle(img, (ox, oy), r, float(rng.uniform(165, 230)), -1)

    # Simulate optical blur + camera sensor noise
    ksize = int(rng.choice([3, 5]))
    img = cv2.GaussianBlur(img, (ksize, ksize), rng.uniform(0.6, 1.3))
    img += rng.normal(0, rng.uniform(5, 11), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def extract_morphology_features(img_u8):
    # Otsu segmentation + largest external contour
    _, mask = cv2.threshold(img_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(16, dtype=np.float64)

    # Merge significant contours for clusters slightly detached by noise
    all_pts = np.vstack(contours)
    main_cnt = max(contours, key=cv2.contourArea)
    n_objs = sum(1 for c in contours if cv2.contourArea(c) > 25)
    area = float(sum(cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 15))
    perim = float(sum(cv2.arcLength(c, True) for c in contours if cv2.contourArea(c) > 15)) + 1e-6
    circularity = (4.0 * np.pi * area) / (perim ** 2)

    x, y, w, h = cv2.boundingRect(all_pts)
    aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
    hull = cv2.convexHull(all_pts)
    hull_area = float(cv2.contourArea(hull)) + 1e-6
    solidity = area / hull_area
    extent = area / (float(w * h) + 1e-6)

    # Rotation/scale-invariant Hu moments (log-transformed)
    moments = cv2.moments(mask)
    hu = cv2.HuMoments(moments).flatten()[:4]
    hu_log = [-np.sign(val) * np.log10(abs(val) + 1e-12) for val in hu]

    # Texture/edge gradient stats via Sobel
    gx = cv2.Sobel(img_u8, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_u8, cv2.CV_64F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    fg_pixels = img_u8[mask > 0]
    fg_mean = float(fg_pixels.mean()) if fg_pixels.size else 0.0
    fg_std = float(fg_pixels.std()) if fg_pixels.size else 0.0

    # Local maxima / perimeter-to-convex-hull ratio separates smooth cells from bumpy clusters
    hull_perim = float(cv2.arcLength(hull, True)) + 1e-6
    convexity = hull_perim / perim
    major_minor = cv2.fitEllipse(main_cnt)[1] if len(main_cnt) >= 5 else (w, h)
    el_ratio = max(major_minor) / (min(major_minor) + 1e-6)

    return np.array([
        area, perim, circularity, aspect_ratio, solidity, extent,
        convexity, float(n_objs), el_ratio,
        fg_mean, fg_std, float(gmag.mean()), *hu_log
    ], dtype=np.float64)


rng_c = np.random.default_rng(42)
X_cv, y_cv, gallery = [], [], {0: [], 1: [], 2: []}
for cls_idx in range(3):
    for k in range(80):
        im = make_morphology_image(cls_idx, rng_c)
        if k < 3:
            gallery[cls_idx].append(im)
        X_cv.append(extract_morphology_features(im))
        y_cv.append(cls_idx)

X_cv = np.asarray(X_cv, dtype=np.float64)
y_cv = np.asarray(y_cv, dtype=int)

cv_models = {
    "Random Forest": RandomForestClassifier(n_estimators=220, random_state=42, n_jobs=-1),
    "MLP Neural Net": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=600, random_state=42)),
    ]),
}
cv_results = {}
rf_cv_preds = None
for name, model in cv_models.items():
    preds = cross_val_predict(model, X_cv, y_cv, cv=cv)
    acc = accuracy_score(y_cv, preds)
    f1 = f1_score(y_cv, preds, average="macro")
    cv_results[name] = {"accuracy": round(float(acc), 4), "macro_f1": round(float(f1), 4)}
    if name == "Random Forest":
        rf_cv_preds = preds

# Plot 3x3 sample gallery + CV confusion matrix
fig = plt.figure(figsize=(11.8, 4.9), constrained_layout=True)
outer = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0])
inner = outer[0, 0].subgridspec(3, 3, wspace=0.06, hspace=0.14)

row_short = ["Spherical", "Filamentous", "Cluster"]
for r in range(3):
    for c in range(3):
        ax_im = fig.add_subplot(inner[r, c])
        ax_im.imshow(gallery[r][c], cmap="gray", vmin=0, vmax=255)
        ax_im.set_xticks([])
        ax_im.set_yticks([])
        if c == 0:
            ax_im.set_ylabel(row_short[r], fontsize=9, fontweight="bold", color=NAVY)
        if r == 0:
            ax_im.set_title(f"Sample {c+1}", fontsize=8.5, color="#4A5568")

ax_cm2 = fig.add_subplot(outer[0, 1])
cm_c = confusion_matrix(y_cv, rf_cv_preds)
disp2 = ConfusionMatrixDisplay(confusion_matrix=cm_c, display_labels=["Spherical", "Filament", "Cluster"])
disp2.plot(ax=ax_cm2, cmap="Teal" if "Teal" in plt.colormaps() else "YlGnBu", colorbar=False, values_format="d")
ax_cm2.set_title(f"5-Fold CV Confusion Matrix\n(Random Forest Acc = {cv_results['Random Forest']['accuracy']*100:.1f}%)")
ax_cm2.set_xlabel("Predicted Morphology")
ax_cm2.set_ylabel("True Morphology")

fig.suptitle(
    "Automated Biological Morphology CV Pipeline (Synthetic 96×96 Images, n = 240, OpenCV + Hu Moments)",
    fontsize=12.0, fontweight="bold", color=NAVY
)
cv_fig_path = os.path.join(FIG_DIR, "cv_morphology_eval.png")
fig.savefig(cv_fig_path, dpi=180, bbox_inches="tight")
plt.close(fig)

summary = {
    "dataset_note": "Synthetic benchmark datasets (seed=42) demonstrating librosa bioacoustics and OpenCV morphology pipelines.",
    "bioacoustics": {
        "n_clips": int(len(y_audio)),
        "sample_rate_hz": SR,
        "duration_s": DUR,
        "n_features": int(X_audio.shape[1]),
        "classes": AUDIO_CLASSES,
        "models_5fold_cv": audio_results,
    },
    "morphology_cv": {
        "n_images": int(len(y_cv)),
        "image_size": f"{IMG_SIZE}x{IMG_SIZE}",
        "n_features": int(X_cv.shape[1]),
        "classes": CV_CLASSES,
        "models_5fold_cv": cv_results,
    },
}
with open(os.path.join(HERE, "metrics_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("=== PROJECT 2A: LIVESTOCK BIOACOUSTICS (n=180, 36 features) ===")
for name, m in audio_results.items():
    print(f"  {name}: Accuracy={m['accuracy']*100:.2f}% | Macro-F1={m['macro_f1']:.4f}")
print("\n=== PROJECT 2B: BIOLOGICAL MORPHOLOGY CV (n=240, 16 features) ===")
for name, m in cv_results.items():
    print(f"  {name}: Accuracy={m['accuracy']*100:.2f}% | Macro-F1={m['macro_f1']:.4f}")
print("  Saved figures:", audio_fig_path, cv_fig_path)
