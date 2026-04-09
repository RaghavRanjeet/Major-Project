#!/usr/bin/env python3
"""
================================================================================
  MICROBIOME-BASED MACHINE LEARNING PIPELINE FOR PARKINSON'S DISEASE
  ─────────────────────────────────────────────────────────────────────
  Methodology aligned with:
      "Machine learning-based meta-analysis reveals gut microbiome
       alterations associated with Parkinson's disease"
      (Nature Communications)

  Input  : final_dataset_species.csv
  Outputs: model_rf.pkl, model_lr.pkl
           feature_importance.csv
           roc_curve.png, feature_importance_plot.png
           biological_interpretation.csv
           full_results.txt
================================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    cross_val_predict,
)
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    classification_report,
    precision_recall_fscore_support,
    confusion_matrix,
    f1_score,
    make_scorer,
)
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
RANDOM_STATE     = 42
TEST_SIZE        = 0.20
CV_FOLDS         = 5
PREVALENCE_CUTOFF = 0.05       # keep taxa present in ≥5 % of samples
PSEUDO_COUNT     = 1e-6        # added before log-transform
TOP_N_FEATURES   = 20          # top features to display / save

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
INPUT_FILE = "final_dataset_species.csv"

# Output file handles
OUT = open("full_results.txt", "w", encoding="utf-8")

def log(msg=""):
    """Print to both terminal and results file."""
    print(msg)
    OUT.write(msg + "\n")


def banner(title):
    log("\n" + "=" * 72)
    log(f"  {title}")
    log("=" * 72)


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 1 ─ DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════
banner("STEP 1: DATA LOADING")

df = pd.read_csv(INPUT_FILE)
y = df["PD"].values
X_raw = df.drop(columns=["PD"])
feature_names_raw = X_raw.columns.tolist()

log(f"  Raw shape           : {X_raw.shape[0]} samples × {X_raw.shape[1]} species")
log(f"  Class distribution  : Control (0) = {(y == 0).sum()},  PD (1) = {(y == 1).sum()}")
log(f"  Imbalance ratio     : 1 : {(y == 0).sum() / (y == 1).sum():.1f}")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2 ─ PREPROCESSING (microbiome best-practices)
# ══════════════════════════════════════════════════════════════════════════════
banner("STEP 2: PREPROCESSING")

# 2a) Prevalence filtering — remove taxa present in < 5 % of samples
prevalence = (X_raw > 0).mean(axis=0)
keep_mask  = prevalence >= PREVALENCE_CUTOFF
X_prev     = X_raw.loc[:, keep_mask]
removed    = (~keep_mask).sum()
log(f"  Prevalence filter (≥{PREVALENCE_CUTOFF*100:.0f}% samples)")
log(f"    Kept   : {keep_mask.sum()} features")
log(f"    Removed: {removed} rare features")

feature_names = X_prev.columns.tolist()

# 2b) Log-transformation with pseudo-count (standard for compositional data)
#     log10(abundance + pseudo-count)
X_log = np.log10(X_prev.values + PSEUDO_COUNT)
log(f"  Log10 transform     : applied (pseudo-count = {PSEUDO_COUNT})")
log(f"  Final feature matrix: {X_log.shape}")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 3 ─ STRATIFIED TRAIN / TEST SPLIT
# ══════════════════════════════════════════════════════════════════════════════
banner("STEP 3: TRAIN / TEST SPLIT (stratified)")

X_train, X_test, y_train, y_test = train_test_split(
    X_log, y,
    test_size    = TEST_SIZE,
    stratify     = y,
    random_state = RANDOM_STATE,
)

log(f"  Train : {X_train.shape[0]} samples  (PD={y_train.sum()}, Ctrl={(y_train==0).sum()})")
log(f"  Test  : {X_test.shape[0]} samples  (PD={y_test.sum()}, Ctrl={(y_test==0).sum()})")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 4 ─ MODEL DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════
banner("STEP 4: MODEL DEFINITIONS")

# 4a) Random Forest — default parameters + balanced class weights
rf = RandomForestClassifier(
    n_estimators  = 500,
    max_depth     = None,
    min_samples_split = 5,
    min_samples_leaf  = 2,
    class_weight  = "balanced",
    random_state  = RANDOM_STATE,
    n_jobs        = -1,
)

# 4b) Logistic Regression (L2 / Ridge) with balanced class weights
#     StandardScaler applied inside pipeline to avoid data leakage
lr_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("lr", LogisticRegression(
        penalty      = "l2",
        C            = 1.0,
        class_weight = "balanced",
        solver       = "lbfgs",
        max_iter     = 5000,
        random_state = RANDOM_STATE,
    )),
])

# 4c) Random Forest + SMOTE (comparison)
rf_smote = ImbPipeline([
    ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
    ("rf", RandomForestClassifier(
        n_estimators      = 500,
        max_depth         = None,
        min_samples_split = 5,
        min_samples_leaf  = 2,
        random_state      = RANDOM_STATE,
        n_jobs            = -1,
    )),
])

# 4d) Logistic Regression + SMOTE (comparison)
lr_smote = ImbPipeline([
    ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
    ("scaler", StandardScaler()),
    ("lr", LogisticRegression(
        penalty      = "l2",
        C            = 1.0,
        solver       = "lbfgs",
        max_iter     = 5000,
        random_state = RANDOM_STATE,
    )),
])

models = {
    "Random Forest (balanced)"   : rf,
    "Logistic Reg L2 (balanced)" : lr_pipe,
    "Random Forest + SMOTE"      : rf_smote,
    "Logistic Reg L2 + SMOTE"    : lr_smote,
}

log("  Defined 4 model configurations:")
for name in models:
    log(f"    • {name}")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 5 ─ STRATIFIED K-FOLD CROSS-VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
banner("STEP 5: STRATIFIED 5-FOLD CROSS-VALIDATION (on training set)")

cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

cv_results = {}
for name, model in models.items():
    auc_scores = cross_val_score(
        model, X_train, y_train,
        cv      = cv,
        scoring = "roc_auc",
        n_jobs  = -1,
    )
    f1_scores = cross_val_score(
        model, X_train, y_train,
        cv      = cv,
        scoring = make_scorer(f1_score, zero_division=0),
        n_jobs  = -1,
    )
    cv_results[name] = {
        "auc_mean": auc_scores.mean(),
        "auc_std" : auc_scores.std(),
        "f1_mean" : f1_scores.mean(),
        "f1_std"  : f1_scores.std(),
        "auc_all" : auc_scores,
    }
    log(f"\n  {name}")
    log(f"    AUC  : {auc_scores.mean():.4f} ± {auc_scores.std():.4f}  "
        f"(folds: {np.round(auc_scores, 3)})")
    log(f"    F1   : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

# Summary table
log("\n  ┌─────────────────────────────────────┬───────────────────┬───────────────────┐")
log("  │ Model                               │ CV AUC            │ CV F1             │")
log("  ├─────────────────────────────────────┼───────────────────┼───────────────────┤")
for name, res in cv_results.items():
    log(f"  │ {name:<35s} │ {res['auc_mean']:.4f} ± {res['auc_std']:.4f} │ "
        f"{res['f1_mean']:.4f} ± {res['f1_std']:.4f} │")
log("  └─────────────────────────────────────┴───────────────────┴───────────────────┘")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 6 ─ FINAL MODEL TRAINING & HELD-OUT TEST EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
banner("STEP 6: FINAL TRAINING & TEST-SET EVALUATION")

# 6a) Random Forest (balanced)
rf.fit(X_train, y_train)
rf_proba = rf.predict_proba(X_test)[:, 1]
rf_pred  = rf.predict(X_test)
rf_auc   = roc_auc_score(y_test, rf_proba)

log("\n  ── Random Forest (balanced) ──")
log(f"  Test AUC  : {rf_auc:.4f}")
log(f"  Confusion Matrix:\n{confusion_matrix(y_test, rf_pred)}")
log(f"\n{classification_report(y_test, rf_pred, target_names=['Control','PD'], zero_division=0)}")

# 6b) Logistic Regression L2 (balanced)
lr_pipe.fit(X_train, y_train)
lr_proba = lr_pipe.predict_proba(X_test)[:, 1]
lr_pred  = lr_pipe.predict(X_test)
lr_auc   = roc_auc_score(y_test, lr_proba)

log("\n  ── Logistic Regression L2 (balanced) ──")
log(f"  Test AUC  : {lr_auc:.4f}")
log(f"  Confusion Matrix:\n{confusion_matrix(y_test, lr_pred)}")
log(f"\n{classification_report(y_test, lr_pred, target_names=['Control','PD'], zero_division=0)}")

# 6c) RF + SMOTE
rf_smote.fit(X_train, y_train)
rf_sm_proba = rf_smote.predict_proba(X_test)[:, 1]
rf_sm_pred  = rf_smote.predict(X_test)
rf_sm_auc   = roc_auc_score(y_test, rf_sm_proba)

log("\n  ── Random Forest + SMOTE ──")
log(f"  Test AUC  : {rf_sm_auc:.4f}")
log(f"  Confusion Matrix:\n{confusion_matrix(y_test, rf_sm_pred)}")
log(f"\n{classification_report(y_test, rf_sm_pred, target_names=['Control','PD'], zero_division=0)}")

# 6d) LR + SMOTE
lr_smote.fit(X_train, y_train)
lr_sm_proba = lr_smote.predict_proba(X_test)[:, 1]
lr_sm_pred  = lr_smote.predict(X_test)
lr_sm_auc   = roc_auc_score(y_test, lr_sm_proba)

log("\n  ── Logistic Regression L2 + SMOTE ──")
log(f"  Test AUC  : {lr_sm_auc:.4f}")
log(f"  Confusion Matrix:\n{confusion_matrix(y_test, lr_sm_pred)}")
log(f"\n{classification_report(y_test, lr_sm_pred, target_names=['Control','PD'], zero_division=0)}")

# Summary
log("\n  ┌─────────────────────────────────────┬────────────┐")
log("  │ Model                               │ Test AUC   │")
log("  ├─────────────────────────────────────┼────────────┤")
log(f"  │ Random Forest (balanced)            │   {rf_auc:.4f}   │")
log(f"  │ Logistic Reg L2 (balanced)          │   {lr_auc:.4f}   │")
log(f"  │ Random Forest + SMOTE              │   {rf_sm_auc:.4f}   │")
log(f"  │ Logistic Reg L2 + SMOTE            │   {lr_sm_auc:.4f}   │")
log("  └─────────────────────────────────────┴────────────┘")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 7 ─ FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════
banner("STEP 7: FEATURE IMPORTANCE ANALYSIS")

# ── 7a) Random Forest feature importances (Gini / MDI) ────────────────────
rf_importances = pd.Series(rf.feature_importances_, index=feature_names)
rf_importances = rf_importances.sort_values(ascending=False)

# ── 7b) Logistic Regression coefficients ──────────────────────────────────
lr_model = lr_pipe.named_steps["lr"]
lr_coefs = pd.Series(lr_model.coef_[0], index=feature_names)
lr_coefs_abs = lr_coefs.abs().sort_values(ascending=False)

# ── 7c) Combined feature importance table ─────────────────────────────────
fi = pd.DataFrame({
    "RF_importance"     : rf_importances,
    "RF_rank"           : range(1, len(rf_importances) + 1),
    "LR_coefficient"    : lr_coefs,
    "LR_abs_coef"       : lr_coefs.abs(),
})
fi["LR_rank"] = fi["LR_abs_coef"].rank(ascending=False).astype(int)
fi = fi.sort_values("RF_importance", ascending=False)

# Save full feature importance
fi.to_csv("feature_importance.csv")
log("  Saved: feature_importance.csv")

# Top-20 by RF
log(f"\n  Top {TOP_N_FEATURES} Features by Random Forest Importance:")
log("  ┌────┬──────────────────────────────────────────────┬────────────┬────────────┐")
log("  │ #  │ Species                                      │ RF Import. │ LR Coef    │")
log("  ├────┼──────────────────────────────────────────────┼────────────┼────────────┤")
for i, (sp, row) in enumerate(fi.head(TOP_N_FEATURES).iterrows(), 1):
    sp_clean = sp.replace("s__", "").replace("_", " ")
    log(f"  │ {i:2d} │ {sp_clean:<44s} │ {row['RF_importance']:10.6f} │ "
        f"{row['LR_coefficient']:+10.4f} │")
log("  └────┴──────────────────────────────────────────────┴────────────┴────────────┘")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 8 ─ BIOLOGICAL INTERPRETATION
# ══════════════════════════════════════════════════════════════════════════════
banner("STEP 8: BIOLOGICAL INTERPRETATION")

# Use Logistic Regression coefficients for direction:
#   Positive coef → PD-enriched   |   Negative coef → Control-enriched
# Only consider features in the top-N by LR absolute coefficient

top_lr = lr_coefs_abs.head(TOP_N_FEATURES * 2).index  # wider pool
bio = pd.DataFrame({
    "species"        : top_lr,
    "LR_coefficient" : lr_coefs[top_lr].values,
    "RF_importance"  : rf_importances.reindex(top_lr).values,
    "direction"      : ["PD-enriched" if lr_coefs[s] > 0 else "Control-enriched"
                        for s in top_lr],
})
bio = bio.sort_values("LR_coefficient", ascending=False)

# Mean relative abundance per group (original scale, before log)
X_prev_arr = X_prev.values
mean_pd   = X_prev_arr[y == 1].mean(axis=0)
mean_ctrl = X_prev_arr[y == 0].mean(axis=0)
abundance_df = pd.DataFrame({
    "mean_PD"   : mean_pd,
    "mean_Ctrl" : mean_ctrl,
}, index=feature_names)

bio["mean_PD"]   = abundance_df.loc[bio["species"], "mean_PD"].values
bio["mean_Ctrl"] = abundance_df.loc[bio["species"], "mean_Ctrl"].values
bio["log2_FC"]   = np.log2((bio["mean_PD"] + PSEUDO_COUNT) /
                           (bio["mean_Ctrl"] + PSEUDO_COUNT))

bio.to_csv("biological_interpretation.csv", index=False)
log("  Saved: biological_interpretation.csv\n")

pd_enriched   = bio[bio["direction"] == "PD-enriched"].head(TOP_N_FEATURES)
ctrl_enriched = bio[bio["direction"] == "Control-enriched"].tail(TOP_N_FEATURES)

log(f"  ── PD-ENRICHED TAXA (positive LR coefficient) ──")
log(f"  {'Species':<45s} {'LR Coef':>9s} {'log2FC':>8s} {'Mean PD':>9s} {'Mean Ctrl':>10s}")
log("  " + "─" * 85)
for _, r in pd_enriched.iterrows():
    sp_clean = r["species"].replace("s__", "").replace("_", " ")
    log(f"  {sp_clean:<45s} {r['LR_coefficient']:+9.4f} {r['log2_FC']:+8.2f} "
        f"{r['mean_PD']:9.4f} {r['mean_Ctrl']:10.4f}")

log(f"\n  ── CONTROL-ENRICHED TAXA (negative LR coefficient) ──")
log(f"  {'Species':<45s} {'LR Coef':>9s} {'log2FC':>8s} {'Mean PD':>9s} {'Mean Ctrl':>10s}")
log("  " + "─" * 85)
for _, r in ctrl_enriched.iterrows():
    sp_clean = r["species"].replace("s__", "").replace("_", " ")
    log(f"  {sp_clean:<45s} {r['LR_coefficient']:+9.4f} {r['log2_FC']:+8.2f} "
        f"{r['mean_PD']:9.4f} {r['mean_Ctrl']:10.4f}")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 9 ─ VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════════
banner("STEP 9: VISUALIZATIONS")

# ── 9a) ROC Curves ────────────────────────────────────────────────────────
fig, ax = plt.subplots(1, 1, figsize=(8, 7))

roc_data = {
    "Random Forest (balanced)"  : (rf_proba,   rf_auc),
    "Logistic Reg L2 (balanced)": (lr_proba,   lr_auc),
    "Random Forest + SMOTE"     : (rf_sm_proba, rf_sm_auc),
    "Logistic Reg L2 + SMOTE"  : (lr_sm_proba, lr_sm_auc),
}

colors = ["#2563EB", "#DC2626", "#059669", "#D97706"]
for (name, (proba, auc_val)), color in zip(roc_data.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, color=color, lw=2.2,
            label=f"{name}  (AUC = {auc_val:.3f})")

ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4, label="Random (AUC = 0.500)")
ax.set_xlabel("False Positive Rate", fontsize=13)
ax.set_ylabel("True Positive Rate", fontsize=13)
ax.set_title("ROC Curves — Parkinson's Disease Classification\n"
             "(Gut Microbiome Species-Level Features)", fontsize=14, fontweight="bold")
ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.05])
ax.grid(True, alpha=0.25)
sns.despine()
fig.tight_layout()
fig.savefig("roc_curve.png", dpi=300, bbox_inches="tight")
plt.close(fig)
log("  Saved: roc_curve.png")


# ── 9b) Feature Importance Plot (Top N, dual-panel) ──────────────────────
fig, axes = plt.subplots(1, 2, figsize=(18, 9))

# Left panel — Random Forest
top_rf = fi.head(TOP_N_FEATURES)
species_labels_rf = [s.replace("s__", "").replace("_", " ") for s in top_rf.index]
colors_rf = ["#DC2626" if lr_coefs[s] > 0 else "#2563EB" for s in top_rf.index]

axes[0].barh(range(TOP_N_FEATURES), top_rf["RF_importance"].values,
             color=colors_rf, edgecolor="white", height=0.7)
axes[0].set_yticks(range(TOP_N_FEATURES))
axes[0].set_yticklabels(species_labels_rf, fontsize=9)
axes[0].invert_yaxis()
axes[0].set_xlabel("Feature Importance (MDI)", fontsize=12)
axes[0].set_title("Random Forest — Top 20 Features", fontsize=13, fontweight="bold")
axes[0].grid(axis="x", alpha=0.25)

# Right panel — Logistic Regression Coefficients (signed)
top_lr_plot = lr_coefs.reindex(lr_coefs_abs.head(TOP_N_FEATURES).index)
species_labels_lr = [s.replace("s__", "").replace("_", " ") for s in top_lr_plot.index]
colors_lr = ["#DC2626" if v > 0 else "#2563EB" for v in top_lr_plot.values]

axes[1].barh(range(TOP_N_FEATURES), top_lr_plot.values,
             color=colors_lr, edgecolor="white", height=0.7)
axes[1].set_yticks(range(TOP_N_FEATURES))
axes[1].set_yticklabels(species_labels_lr, fontsize=9)
axes[1].invert_yaxis()
axes[1].set_xlabel("Coefficient (L2 Logistic Regression)", fontsize=12)
axes[1].set_title("Logistic Regression — Top 20 Features", fontsize=13, fontweight="bold")
axes[1].axvline(0, color="black", lw=0.8, alpha=0.5)
axes[1].grid(axis="x", alpha=0.25)

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="#DC2626", label="PD-enriched"),
    Patch(facecolor="#2563EB", label="Control-enriched"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=2,
           fontsize=12, framealpha=0.9, bbox_to_anchor=(0.5, -0.02))

fig.suptitle("Gut Microbiome Species Associated with Parkinson's Disease",
             fontsize=15, fontweight="bold", y=1.01)
sns.despine()
fig.tight_layout()
fig.savefig("feature_importance_plot.png", dpi=300, bbox_inches="tight")
plt.close(fig)
log("  Saved: feature_importance_plot.png")


# ── 9c) Cross-Validation AUC Box Plot ────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
cv_box_data = [cv_results[name]["auc_all"] for name in cv_results]
cv_labels   = [name.replace(" (balanced)", "\n(balanced)").replace(" + SMOTE", "\n+ SMOTE")
               for name in cv_results]

bp = ax.boxplot(cv_box_data, labels=cv_labels, patch_artist=True, widths=0.5)
box_colors = ["#2563EB", "#DC2626", "#059669", "#D97706"]
for patch, color in zip(bp["boxes"], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.65)

ax.set_ylabel("ROC-AUC", fontsize=13)
ax.set_title("Cross-Validation AUC Distribution (5-Fold)", fontsize=14, fontweight="bold")
ax.grid(axis="y", alpha=0.25)
ax.set_ylim([0, 1.1])
sns.despine()
fig.tight_layout()
fig.savefig("cv_auc_boxplot.png", dpi=300, bbox_inches="tight")
plt.close(fig)
log("  Saved: cv_auc_boxplot.png")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 10 ─ SAVE MODELS
# ══════════════════════════════════════════════════════════════════════════════
banner("STEP 10: SAVING MODELS")

joblib.dump(rf,      "model_rf.pkl")
joblib.dump(lr_pipe, "model_lr.pkl")
log("  Saved: model_rf.pkl  (Random Forest)")
log("  Saved: model_lr.pkl  (Logistic Regression L2 pipeline)")

# Also save the preprocessing metadata
meta_info = {
    "feature_names"    : feature_names,
    "prevalence_cutoff": PREVALENCE_CUTOFF,
    "pseudo_count"     : PSEUDO_COUNT,
    "random_state"     : RANDOM_STATE,
    "n_train"          : X_train.shape[0],
    "n_test"           : X_test.shape[0],
}
joblib.dump(meta_info, "preprocessing_meta.pkl")
log("  Saved: preprocessing_meta.pkl")


# ══════════════════════════════════════════════════════════════════════════════
#  FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
banner("PIPELINE COMPLETE")

log(f"""
  Dataset         : {INPUT_FILE}
  Samples          : {X_raw.shape[0]} (train={X_train.shape[0]}, test={X_test.shape[0]})
  Features (raw)   : {X_raw.shape[1]} species
  Features (final) : {len(feature_names)} (after prevalence filter)
  Class balance    : Control={int((y==0).sum())} / PD={int((y==1).sum())}

  Cross-Validation (5-fold, training set):
    Best AUC model : {max(cv_results, key=lambda k: cv_results[k]['auc_mean'])}
    Best AUC        : {max(r['auc_mean'] for r in cv_results.values()):.4f}

  Test-Set Performance:
    RF (balanced)   AUC = {rf_auc:.4f}
    LR L2 (balanced) AUC = {lr_auc:.4f}
    RF + SMOTE      AUC = {rf_sm_auc:.4f}
    LR L2 + SMOTE   AUC = {lr_sm_auc:.4f}

  Output files:
    model_rf.pkl                  — trained Random Forest model
    model_lr.pkl                  — trained Logistic Regression pipeline
    preprocessing_meta.pkl        — feature names & preprocessing params
    feature_importance.csv        — all feature importances & coefficients
    biological_interpretation.csv — PD vs Control enrichment analysis
    roc_curve.png                 — ROC curves for all models
    feature_importance_plot.png   — top 20 features (dual panel)
    cv_auc_boxplot.png            — cross-validation AUC distribution
    full_results.txt              — complete text log of all results
""")

log("  ✅  Ready for publication-level analysis!")

OUT.close()
