"""
Project 3: Reproducible Visualization & Summary Analysis of Nigerian Indigenous Piglet
Isoflurane Anaesthesia Data (Tables 1-4 from G. M. Gopep manuscript).
Author: Guse Mantong Gopep, DVM, MSc

Data provenance:
  - REAL experimental summary data (mean +/- SD, n = 4 six-week-old Nigerian Indigenous piglets)
    transcribed verbatim from Tables 1-4 of Isoflurane_Gopep.docx.
  - Note: Only aggregate summary statistics (mean +/- SD) are available, so no fabricated
    individual-animal values or p-values are generated.
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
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
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
})

vitals = pd.read_csv(os.path.join(DATA_DIR, "isoflurane_vitals_glucose.csv"))
haem = pd.read_csv(os.path.join(DATA_DIR, "isoflurane_haematology.csv"))

t = vitals["time_min"].values

# Percent changes from baseline (0 min)
pct_temp = 100.0 * (vitals["temp_mean_c"] - vitals.loc[0, "temp_mean_c"]) / vitals.loc[0, "temp_mean_c"]
pct_pulse = 100.0 * (vitals["pulse_mean_bpm"] - vitals.loc[0, "pulse_mean_bpm"]) / vitals.loc[0, "pulse_mean_bpm"]
pct_resp = 100.0 * (vitals["resp_mean_cpm"] - vitals.loc[0, "resp_mean_cpm"]) / vitals.loc[0, "resp_mean_cpm"]
pct_gluc = 100.0 * (vitals["glucose_mean_mgdl"] - vitals.loc[0, "glucose_mean_mgdl"]) / vitals.loc[0, "glucose_mean_mgdl"]

# Haematology % change from t=0 to t=30 min
haem["pct_change_30m"] = 100.0 * (haem["t30_mean"] - haem["t0_mean"]) / haem["t0_mean"]
haem["pct_change_10m"] = 100.0 * (haem["t10_mean"] - haem["t0_mean"]) / haem["t0_mean"]

induction_s = (40.0, 10.0)
recovery_s = (720.0, 70.0)

fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2), constrained_layout=True)

# Panel 1: Rectal Temp & Respiratory Rate (dual y-axis)
ax = axes[0, 0]
ax_r = ax.twinx()
l1 = ax.errorbar(t, vitals["temp_mean_c"], yerr=vitals["temp_sd_c"], color=NAVY, marker="o",
                 linewidth=2.2, capsize=4, label="Rectal Temp (°C)")
l2 = ax_r.errorbar(t, vitals["resp_mean_cpm"], yerr=vitals["resp_sd_cpm"], color=TEAL, marker="s",
                   linestyle="--", linewidth=2.2, capsize=4, label="Respiratory Rate (cyc/min)")
ax.set_title("A. Thermoregulatory & Respiratory Depression")
ax.set_xlabel("Anaesthesia Duration (min)")
ax.set_ylabel("Rectal Temperature (°C)", color=NAVY)
ax_r.set_ylabel("Respiratory Rate (cycles/min)", color=TEAL)
ax.set_xticks(t)
ax.set_ylim(36.7, 40.0)
ax_r.set_ylim(0, 62)
ax.grid(True, alpha=0.8)
ax.spines["top"].set_visible(False)
ax_r.spines["top"].set_visible(False)
lines = [l1, l2]
labels = [l.get_label() for l in lines]
ax.legend(lines, labels, loc="upper right", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E0")

# Panel 2: Pulse Rate & Blood Glucose (dual y-axis)
ax = axes[0, 1]
ax_r = ax.twinx()
l1 = ax.errorbar(t, vitals["pulse_mean_bpm"], yerr=vitals["pulse_sd_bpm"], color=CORAL, marker="^",
                 linewidth=2.2, capsize=4, label="Pulse Rate (bpm)")
l2 = ax_r.errorbar(t, vitals["glucose_mean_mgdl"], yerr=vitals["glucose_sd_mgdl"], color=AMBER, marker="D",
                   linestyle="--", linewidth=2.2, capsize=4, label="Blood Glucose (mg/dL)")
ax.set_title("B. Initial Tachycardia & Stress Hyperglycaemia")
ax.set_xlabel("Anaesthesia Duration (min)")
ax.set_ylabel("Pulse Rate (beats/min)", color=CORAL)
ax_r.set_ylabel("Blood Glucose (mg/dL)", color="#9B6E00")
ax.set_xticks(t)
ax.set_ylim(95, 255)
ax_r.set_ylim(75, 200)
ax.grid(True, alpha=0.8)
ax.spines["top"].set_visible(False)
ax_r.spines["top"].set_visible(False)
lines = [l1, l2]
labels = [l.get_label() for l in lines]
ax.legend(lines, labels, loc="upper left", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E0")

# Panel 3: Relative % Change from Baseline across Vitals & Glucose
ax = axes[1, 0]
x_pos = np.arange(len(t))
w = 0.20
ax.bar(x_pos - 1.5 * w, pct_temp, w, color=NAVY, label="Temp")
ax.bar(x_pos - 0.5 * w, pct_resp, w, color=TEAL, label="Resp. Rate")
ax.bar(x_pos + 0.5 * w, pct_pulse, w, color=CORAL, label="Pulse Rate")
ax.bar(x_pos + 1.5 * w, pct_gluc, w, color=AMBER, label="Blood Glucose")
ax.axhline(0, color="#4A5568", linewidth=0.9)
ax.set_title("C. Relative Change from Baseline (%)")
ax.set_xlabel("Time Interval (min)")
ax.set_ylabel("Percent Change vs. 0 min (%)")
ax.set_xticks(x_pos)
ax.set_xticklabels([f"{int(tm)} min" for tm in t])
ax.set_ylim(-68, 86)
ax.grid(True, axis="y", alpha=0.8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="upper left", ncol=2, fontsize=8.2, frameon=True, facecolor="white", edgecolor="#CBD5E0")
# Annotate the three peak shifts at 20 min
ax.text(2 - 0.5 * w, pct_resp.iloc[2] - 4.0, f"{pct_resp.iloc[2]:.1f}%", ha="center", va="top", fontsize=7.6, color=TEAL, fontweight="bold")
ax.text(2 + 0.5 * w, pct_pulse.iloc[2] + 2.5, f"+{pct_pulse.iloc[2]:.1f}%", ha="center", va="bottom", fontsize=7.6, color=CORAL, fontweight="bold")
ax.text(2 + 1.5 * w, pct_gluc.iloc[2] + 2.5, f"+{pct_gluc.iloc[2]:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#9B6E00", fontweight="bold")

# Panel 4: Haematology % Change at 10 min and 30 min (red-cell stability vs leukocyte shift)
ax = axes[1, 1]
idx_h = np.arange(len(haem))
hh = 0.36
ax.barh(idx_h - hh / 2, haem["pct_change_10m"], hh, color="#7FB3B0", label="0 → 10 min")
ax.barh(idx_h + hh / 2, haem["pct_change_30m"], hh, color=NAVY, label="0 → 30 min")
ax.axvline(0, color="#4A5568", linewidth=0.9)
ax.set_yticks(idx_h)
ax.set_yticklabels(haem["parameter"])
ax.invert_yaxis()
ax.set_title("D. Haematological Indices Stability (% Change vs. 0 min)")
ax.set_xlabel("Percent Change vs. Baseline (%)")
ax.set_xlim(-22, 50)
ax.grid(True, axis="x", alpha=0.8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white", edgecolor="#CBD5E0")

fig.suptitle(
    "Isoflurane Anaesthesia (1.82%, 1.3× MAC) in Nigerian Indigenous Piglets (n = 4, Mean ± SD)  |  "
    f"Induction: {induction_s[0]:.0f}±{induction_s[1]:.0f}s  •  Recovery: {recovery_s[0]:.0f}±{recovery_s[1]:.0f}s",
    fontsize=12.0, fontweight="bold", color=NAVY
)
fig_path = os.path.join(FIG_DIR, "piglet_isoflurane_trajectories.png")
fig.savefig(fig_path, dpi=180, bbox_inches="tight")
plt.close(fig)

summary = {
    "dataset_note": "Real experimental summary data (mean +/- SD, n=4) transcribed verbatim from Tables 1-4 of Isoflurane_Gopep.docx.",
    "induction_time_s": {"mean": induction_s[0], "sd": induction_s[1]},
    "recovery_time_s": {"mean": recovery_s[0], "sd": recovery_s[1]},
    "vitals_key_shifts": {
        "rectal_temp_0_to_30_pct": round(float(pct_temp.iloc[3]), 2),
        "resp_rate_0_to_20_nadir_pct": round(float(pct_resp.iloc[2]), 2),
        "pulse_rate_0_to_20_peak_pct": round(float(pct_pulse.iloc[2]), 2),
        "blood_glucose_0_to_20_peak_pct": round(float(pct_gluc.iloc[2]), 2),
    },
    "haematology_max_rbc_index_abs_pct_change_30m": round(
        float(haem.loc[haem["parameter"].isin(["PCV", "HGB", "RBC", "MCV", "MCH", "MCHC"]), "pct_change_30m"].abs().max()), 2
    ),
    "neutrophils_0_to_30_pct": round(float(haem.loc[haem["parameter"] == "Neutrophils", "pct_change_30m"].iloc[0]), 2),
    "lymphocytes_0_to_30_pct": round(float(haem.loc[haem["parameter"] == "Lymphocytes", "pct_change_30m"].iloc[0]), 2),
}
with open(os.path.join(HERE, "metrics_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("=== PROJECT 3: PIGLET ISOFLURANE SUMMARY (n=4, Real Manuscript Tables 1-4) ===")
print(f"  Induction: {induction_s[0]:.0f} ± {induction_s[1]:.0f} s | Recovery: {recovery_s[0]:.0f} ± {recovery_s[1]:.0f} s ({recovery_s[0]/60:.1f} min)")
print(f"  Rectal Temp (0→30 min): {pct_temp.iloc[3]:+.2f}%  (39.05°C → 38.00°C)")
print(f"  Resp. Rate (0→20 min nadir): {pct_resp.iloc[2]:+.2f}%  (32 → 15 cycles/min)")
print(f"  Pulse Rate (0→20 min peak): {pct_pulse.iloc[2]:+.2f}%  (141 → 214 bpm)")
print(f"  Blood Glucose (0→20 min peak): {pct_gluc.iloc[2]:+.2f}%  (98.0 → 164.7 mg/dL)")
print(f"  Max |% change| across erythroid indices (PCV/HGB/RBC/MCV/MCH/MCHC) at 30 min: {summary['haematology_max_rbc_index_abs_pct_change_30m']:.2f}%")
print(f"  Leukocyte shift (0→30 min): Neutrophils {summary['neutrophils_0_to_30_pct']:+.2f}%, Lymphocytes {summary['lymphocytes_0_to_30_pct']:+.2f}%")
print("  Saved figure:", fig_path)
