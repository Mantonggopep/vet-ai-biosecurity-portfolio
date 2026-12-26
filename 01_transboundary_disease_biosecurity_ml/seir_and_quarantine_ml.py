"""
Project 1: Transboundary Animal Disease SEIR Simulation & Quarantine Risk ML
Author: Guse Mantong Gopep, DVM, MSc

Data provenance:
  - SEIR parameters are illustrative livestock/transboundary disease benchmarks (R0=2.8, N=10,000).
  - Consignment inspection dataset (n=1,500) is SYNTHETIC (fixed seed=42) to demonstrate
    reproducible risk-scoring pipelines without exposing confidential NAQS operational records.
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, average_precision_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

NAVY = "#1F3864"
TEAL = "#1B7F79"
CORAL = "#C84B31"
AMBER = "#D49A2A"
SLATE = "#4A5568"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E0",
    "axes.linewidth": 0.9,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
})


# ---------------------------------------------------------------------------
# PART A: SEIR Outbreak Simulation with Quarantine & Vaccination Scenarios
# ---------------------------------------------------------------------------
def simulate_seir(N=10000, R0=2.8, latent_days=3.0, infectious_days=7.0,
                  quarantine_reduction=0.0, vacc_coverage=0.0, days=120, I0=10):
    sigma = 1.0 / latent_days
    gamma = 1.0 / infectious_days
    beta = R0 * gamma * (1.0 - quarantine_reduction)

    V0 = N * vacc_coverage
    S0 = N - I0 - V0
    E0 = 0.0
    R0_init = V0

    def rhs(_t, y):
        S, E, I, R = y
        dS = -beta * S * I / N
        dE = beta * S * I / N - sigma * E
        dI = sigma * E - gamma * I
        dR = gamma * I
        return [dS, dE, dI, dR]

    t_eval = np.linspace(0, days, days + 1)
    sol = solve_ivp(rhs, (0, days), [S0, E0, I0, R0_init], t_eval=t_eval, rtol=1e-7, atol=1e-9)
    return t_eval, sol.y


scenarios = {
    "No Intervention": dict(quarantine_reduction=0.00, vacc_coverage=0.00, color=CORAL, ls="-"),
    "Border Quarantine (35% ↓ β)": dict(quarantine_reduction=0.35, vacc_coverage=0.00, color=AMBER, ls="--"),
    "Herd Vaccination (50% immune)": dict(quarantine_reduction=0.00, vacc_coverage=0.50, color=TEAL, ls="-."),
    "Combined (Quarantine + Vacc.)": dict(quarantine_reduction=0.35, vacc_coverage=0.50, color=NAVY, ls="-"),
}

N_HERD = 10000
seir_summary = {}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), constrained_layout=True)

baseline_peak = None
for label, cfg in scenarios.items():
    t, (S, E, I, R) = simulate_seir(
        N=N_HERD,
        R0=2.8,
        quarantine_reduction=cfg["quarantine_reduction"],
        vacc_coverage=cfg["vacc_coverage"],
    )
    peak_i = float(np.max(I))
    peak_day = int(t[np.argmax(I)])
    # Cumulative infected excluding initially vaccinated
    init_immune = N_HERD * cfg["vacc_coverage"]
    total_infected = float(R[-1] - init_immune)
    if baseline_peak is None:
        baseline_peak = peak_i
    reduction_pct = 100.0 * (1.0 - peak_i / baseline_peak)
    seir_summary[label] = {
        "peak_infectious": round(peak_i, 1),
        "peak_day": peak_day,
        "cumulative_infected": round(total_infected, 1),
        "peak_reduction_pct": round(reduction_pct, 1),
    }
    ax1.plot(t, I, label=f"{label} (peak: {peak_i:,.0f})", color=cfg["color"], linestyle=cfg["ls"], linewidth=2.3)

ax1.set_title("Active Infectious Animals Over 120 Days")
ax1.set_xlabel("Days Since Index Case")
ax1.set_ylabel("Active Infectious Count (Head)")
ax1.grid(True, alpha=0.8)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.set_ylim(0, 2480)
ax1.legend(loc="upper center", ncol=2, fontsize=7.9, frameon=True, facecolor="white", edgecolor="#CBD5E0")

# Right panel: Heatmap of peak infection reduction (%) across quarantine × vaccination grid
q_vals = np.linspace(0.0, 0.50, 6)
v_vals = np.linspace(0.0, 0.70, 8)
grid = np.zeros((len(q_vals), len(v_vals)))
for i, q in enumerate(q_vals):
    for j, v in enumerate(v_vals):
        _, (_, _, I_g, _) = simulate_seir(N=N_HERD, R0=2.8, quarantine_reduction=q, vacc_coverage=v)
        grid[i, j] = 100.0 * (1.0 - float(np.max(I_g)) / baseline_peak)

im = ax2.imshow(grid, origin="lower", aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
ax2.set_xticks(range(len(v_vals)))
ax2.set_xticklabels([f"{int(round(v*100))}%" for v in v_vals])
ax2.set_yticks(range(len(q_vals)))
ax2.set_yticklabels([f"{int(round(q*100))}%" for q in q_vals])
ax2.set_xlabel("Pre-Existing / Herd Vaccination Coverage")
ax2.set_ylabel("Border Quarantine Transmission Reduction (↓ β)")
ax2.set_title("Peak Outbreak Reduction (%) Grid")

for i in range(len(q_vals)):
    for j in range(len(v_vals)):
        val = grid[i, j]
        txt_col = "white" if val >= 60 else "#1A202C"
        ax2.text(j, i, f"{val:.0f}%", ha="center", va="center", fontsize=7.5, color=txt_col, fontweight="bold")

cbar = fig.colorbar(im, ax=ax2, shrink=0.92)
cbar.set_label("Peak Reduction vs. Baseline (%)", fontsize=9)

fig.suptitle(
    "Transboundary Livestock Disease SEIR Simulation  |  N = 10,000, R₀ = 2.8, Latent = 3d, Infectious = 7d",
    fontsize=12.5, fontweight="bold", color=NAVY
)
seir_fig_path = os.path.join(FIG_DIR, "seir_quarantine_intervention.png")
fig.savefig(seir_fig_path, dpi=180, bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------------------
# PART B: Synthetic Quarantine Consignment Risk Classifier (5-Fold Stratified CV)
# ---------------------------------------------------------------------------
def make_synthetic_quarantine_data(n=1500, seed=42):
    rng = np.random.default_rng(seed)
    origin_risk = np.clip(rng.normal(0.45, 0.22, n), 0.02, 0.99)
    vacc_cert_valid = rng.binomial(1, 0.72, n)
    herd_size = rng.integers(15, 650, n)
    transport_hours = np.clip(rng.gamma(3.0, 4.5, n), 1.0, 48.0)
    rainfall_anomaly = rng.normal(0.0, 1.2, n)
    prior_compliance = np.clip(rng.beta(5.5, 2.0, n), 0.05, 0.99)
    clinical_score = np.clip(rng.exponential(1.4, n), 0.0, 10.0)
    species = rng.choice(["Cattle", "Poultry", "Small_Ruminants", "Swine", "Aquaculture"], size=n, p=[0.30, 0.28, 0.18, 0.12, 0.12])

    species_eff = {"Cattle": 0.20, "Poultry": 0.35, "Small_Ruminants": 0.10, "Swine": 0.30, "Aquaculture": 0.15}
    sp_term = np.array([species_eff[s] for s in species])

    logit = (
        -2.0
        + 3.4 * origin_risk
        - 1.65 * vacc_cert_valid
        + 0.0022 * herd_size
        + 0.048 * transport_hours
        + 0.32 * np.maximum(rainfall_anomaly, 0)
        - 2.2 * prior_compliance
        + 0.42 * clinical_score
        + sp_term
        + rng.normal(0, 0.65, n)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    high_risk = rng.binomial(1, prob)

    df = pd.DataFrame({
        "origin_disease_risk": np.round(origin_risk, 3),
        "vacc_cert_valid": vacc_cert_valid,
        "herd_size": herd_size,
        "transport_hours": np.round(transport_hours, 1),
        "rainfall_anomaly_z": np.round(rainfall_anomaly, 2),
        "prior_compliance_score": np.round(prior_compliance, 3),
        "clinical_screening_score": np.round(clinical_score, 2),
        "species_group": species,
        "high_risk_flag": high_risk,
    })
    return df


df = make_synthetic_quarantine_data(n=1500, seed=42)
X = df.drop(columns=["high_risk_flag"])
y = df["high_risk_flag"].values

num_cols = [
    "origin_disease_risk", "vacc_cert_valid", "herd_size", "transport_hours",
    "rainfall_anomaly_z", "prior_compliance_score", "clinical_screening_score"
]
cat_cols = ["species_group"]

preproc = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_cols),
])

models = {
    "Logistic Regression": (
        Pipeline([("prep", preproc), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
        NAVY,
    ),
    "Random Forest": (
        Pipeline([("prep", preproc), ("clf", RandomForestClassifier(n_estimators=250, max_depth=8, random_state=42, n_jobs=-1))]),
        TEAL,
    ),
    "Gradient Boosting": (
        Pipeline([("prep", preproc), ("clf", GradientBoostingClassifier(n_estimators=160, learning_rate=0.06, max_depth=3, random_state=42))]),
        CORAL,
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
mean_fpr = np.linspace(0, 1, 200)
ml_metrics = {}
perm_imp_accum = np.zeros(len(X.columns))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), constrained_layout=True)

for name, (pipe, color) in models.items():
    aucs, pr_aucs, f1s, tprs = [], [], [], []
    for tr_idx, va_idx in cv.split(X, y):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_va)[:, 1]
        pred = (proba >= 0.5).astype(int)
        aucs.append(roc_auc_score(y_va, proba))
        pr_aucs.append(average_precision_score(y_va, proba))
        f1s.append(f1_score(y_va, pred))
        fpr, tpr, _ = roc_curve(y_va, proba)
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        tprs[-1][0] = 0.0
        if name == "Gradient Boosting":
            pi = permutation_importance(pipe, X_va, y_va, n_repeats=10, random_state=42, scoring="roc_auc")
            perm_imp_accum += pi.importances_mean

    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    ml_metrics[name] = {
        "roc_auc_mean": round(float(np.mean(aucs)), 4),
        "roc_auc_sd": round(float(np.std(aucs)), 4),
        "pr_auc_mean": round(float(np.mean(pr_aucs)), 4),
        "f1_mean": round(float(np.mean(f1s)), 4),
    }
    ax1.plot(mean_fpr, mean_tpr, color=color, linewidth=2.2,
             label=f"{name} (AUC = {np.mean(aucs):.3f} ± {np.std(aucs):.3f})")

ax1.plot([0, 1], [0, 1], linestyle=":", color="#A0AEC0", linewidth=1.2, label="Random Baseline (AUC = 0.500)")
ax1.set_title("5-Fold Stratified CV ROC Curves")
ax1.set_xlabel("False Positive Rate")
ax1.set_ylabel("True Positive Rate")
ax1.grid(True, alpha=0.8)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E0")

# Permutation feature importance from Gradient Boosting
perm_imp_mean = perm_imp_accum / 5.0
label_map = {
    "origin_disease_risk": "Origin Disease Risk Index",
    "vacc_cert_valid": "Vaccination Cert. Valid",
    "herd_size": "Consignment Herd Size",
    "transport_hours": "Transport Duration (hrs)",
    "rainfall_anomaly_z": "Seasonal Rainfall Anomaly",
    "prior_compliance_score": "Prior Compliance Score",
    "clinical_screening_score": "Clinical Screening Score",
    "species_group": "Species Group",
}
feat_labels = [label_map[c] for c in X.columns]
order = np.argsort(perm_imp_mean)
ax2.barh([feat_labels[i] for i in order], perm_imp_mean[order], color=TEAL, edgecolor=NAVY, linewidth=0.5, height=0.65)
ax2.set_title("Permutation Importance (Gradient Boosting, CV ΔAUC)")
ax2.set_xlabel("Mean Decrease in ROC-AUC When Permuted")
ax2.grid(True, axis="x", alpha=0.8)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
for idx_pos, val in enumerate(perm_imp_mean[order]):
    ax2.text(max(val, 0) + 0.004, idx_pos, f"{val:.3f}", va="center", fontsize=8.2, color=NAVY)
ax2.set_xlim(0, max(perm_imp_mean) * 1.22)

fig.suptitle(
    f"Quarantine Consignment Risk Classifier (Synthetic Demo Data, n = {len(df):,}, Positive Rate = {y.mean()*100:.1f}%)",
    fontsize=12.2, fontweight="bold", color=NAVY
)
ml_fig_path = os.path.join(FIG_DIR, "quarantine_risk_ml_eval.png")
fig.savefig(ml_fig_path, dpi=180, bbox_inches="tight")
plt.close(fig)

summary = {
    "dataset_note": "Synthetic benchmark data (seed=42); zero confidential agency records used.",
    "n_samples": int(len(df)),
    "positive_rate_pct": round(float(y.mean() * 100), 1),
    "seir_scenarios": seir_summary,
    "classifiers_5fold_cv": ml_metrics,
    "top_features": [
        {"feature": feat_labels[i], "delta_auc": round(float(perm_imp_mean[i]), 4)}
        for i in order[::-1]
    ],
}
with open(os.path.join(HERE, "metrics_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("=== PROJECT 1: SEIR OUTBREAK SUMMARY (N=10,000, R0=2.8) ===")
for k, v in seir_summary.items():
    print(f"  {k}: peak={v['peak_infectious']} (day {v['peak_day']}), cum_inf={v['cumulative_infected']}, reduction={v['peak_reduction_pct']}%")

print("\n=== PROJECT 1: QUARANTINE RISK CLASSIFIER (5-FOLD CV, n=1,500) ===")
print(f"  Positive class prevalence: {y.mean()*100:.1f}%")
for name, m in ml_metrics.items():
    print(f"  {name}: ROC-AUC={m['roc_auc_mean']:.4f} +/- {m['roc_auc_sd']:.4f} | PR-AUC={m['pr_auc_mean']:.4f} | F1={m['f1_mean']:.4f}")
print("  Saved figures:", seir_fig_path, ml_fig_path)
