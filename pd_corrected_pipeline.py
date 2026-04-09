"""
================================================================================
  CORRECTED PIPELINE -- Microbiome PD Classification
  --------------------------------------------------
  Fixes data leakage in the original pipeline:
    - Feature selection inside sklearn Pipeline (no leakage)
    - Nested cross-validation (outer 5-fold, inner 3-fold)
    - SHAP computed on final model only
    - Honest, reproducible AUC estimates
================================================================================
"""

import os, warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    StratifiedKFold, RepeatedStratifiedKFold,
    cross_val_score, cross_val_predict, GridSearchCV,
)
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline

import shap
import joblib

warnings.filterwarnings("ignore")
np.random.seed(42)

RANDOM_STATE = 42
PREVALENCE   = 0.05
PSEUDO       = 1e-6
TOP_N        = 20
OUTER_FOLDS  = 5
INNER_FOLDS  = 3
REPEATS      = 10

DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(DIR)

sns.set_style("whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 11,
    "axes.titlesize": 14, "axes.titleweight": "bold",
    "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
})

LOG = open("corrected_results.txt", "w", encoding="utf-8")

def log(msg=""):
    print(msg); LOG.write(msg + "\n")

def banner(title):
    log("\n" + "=" * 72); log(f"  {title}"); log("=" * 72)

def section(title):
    log(f"\n  -- {title} --")

def clean(name):
    return name.replace("s__", "").replace("_", " ")

def make_lr_pipeline(k="all"):
    steps = [("scaler", StandardScaler())]
    if k != "all":
        steps.append(("select", SelectKBest(f_classif, k=k)))
    steps.append(("lr", LogisticRegression(
        penalty="l2", C=1.0, class_weight="balanced",
        solver="lbfgs", max_iter=5000, random_state=RANDOM_STATE,
    )))
    return Pipeline(steps)

def make_rf_pipeline(k="all"):
    steps = [("scaler", StandardScaler())]
    if k != "all":
        steps.append(("select", SelectKBest(f_classif, k=k)))
    steps.append(("rf", RandomForestClassifier(
        n_estimators=500, min_samples_split=5, min_samples_leaf=2,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1,
    )))
    return Pipeline(steps)


def main():
    # =================================================================
    #  STEP 0  DATA LOADING
    # =================================================================
    banner("STEP 0 -- DATA LOADING & PREPROCESSING")

    df = pd.read_csv("final_dataset_species.csv")
    y = df["PD"].values
    X_raw = df.drop(columns=["PD"])

    prevalence = (X_raw > 0).mean(axis=0)
    keep = prevalence >= PREVALENCE
    X_filt = X_raw.loc[:, keep]
    feature_names = X_filt.columns.tolist()
    X = np.log10(X_filt.values + PSEUDO)
    n_samples, n_features = X.shape

    log(f"  Samples      : {n_samples}")
    log(f"  PD / Control : {int(y.sum())} / {int((y == 0).sum())}")
    log(f"  Raw features : {df.shape[1] - 1}")
    log(f"  After filter : {n_features}  (prevalence >= {PREVALENCE*100:.0f}%)")

    # =================================================================
    #  STEP 1  EXPLAIN THE FIX
    # =================================================================
    banner("STEP 1 -- WHY THE OLD AUC WAS INFLATED")
    log("""
  The old pipeline ranked features using LR coefficients fitted on ALL
  77 samples (including future test folds), then evaluated subsets of
  those pre-selected features via CV.  This is data leakage.

  FIX: SelectKBest is now INSIDE the sklearn Pipeline.
  On each CV fold, feature selection uses ONLY training data.
""")

    # =================================================================
    #  STEP 2  NESTED CROSS-VALIDATION
    # =================================================================
    banner("STEP 2 -- NESTED CV (Outer 5-fold, Inner 3-fold)")
    log("  Outer loop: generalisation estimate")
    log("  Inner loop: tunes C for LR via GridSearchCV")
    log("  Feature selection (SelectKBest) is INSIDE the pipeline.\n")

    outer_cv = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True,
                               random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True,
                               random_state=RANDOM_STATE)
    param_grid = {"lr__C": [0.01, 0.1, 1.0, 10.0]}

    feature_configs = {
        f"Full ({n_features})": "all",
        "Top 30": 30,
        "Top 20": 20,
    }

    results_rows = []

    for set_name, k in feature_configs.items():
        section(f"Evaluating: {set_name} features")

        # LR with nested CV
        inner_pipe = make_lr_pipeline(k=k)
        grid = GridSearchCV(inner_pipe, param_grid, cv=inner_cv,
                            scoring="roc_auc", refit=True, n_jobs=1)
        lr_scores = cross_val_score(grid, X, y, cv=outer_cv,
                                    scoring="roc_auc", n_jobs=1)

        # RF outer CV
        rf_pipe = make_rf_pipeline(k=k)
        rf_scores = cross_val_score(rf_pipe, X, y, cv=outer_cv,
                                    scoring="roc_auc", n_jobs=1)

        log(f"    LR L2 :  AUC = {lr_scores.mean():.4f} +/- {lr_scores.std():.4f}  "
            f"[{', '.join(f'{s:.3f}' for s in lr_scores)}]")
        log(f"    RF    :  AUC = {rf_scores.mean():.4f} +/- {rf_scores.std():.4f}  "
            f"[{', '.join(f'{s:.3f}' for s in rf_scores)}]")

        results_rows.append({"feature_set": set_name,
            "n_features": k if k != "all" else n_features,
            "model": "LR", "AUC_mean": round(lr_scores.mean(), 4),
            "AUC_std": round(lr_scores.std(), 4)})
        results_rows.append({"feature_set": set_name,
            "n_features": k if k != "all" else n_features,
            "model": "RF", "AUC_mean": round(rf_scores.mean(), 4),
            "AUC_std": round(rf_scores.std(), 4)})

    # =================================================================
    #  STEP 3  REPEATED CV FOR STABILITY
    # =================================================================
    banner("STEP 3 -- REPEATED STRATIFIED CV (10x5-fold)")

    rskf = RepeatedStratifiedKFold(n_splits=OUTER_FOLDS, n_repeats=REPEATS,
                                   random_state=RANDOM_STATE)

    for k_val, label in [(30, "LR Top-30"), (20, "LR Top-20"),
                         ("all", f"LR Full ({n_features})")]:
        pipe = make_lr_pipeline(k=k_val)
        auc = cross_val_score(pipe, X, y, cv=rskf, scoring="roc_auc", n_jobs=1)
        log(f"  {label:20s}  AUC = {auc.mean():.4f} +/- {auc.std():.4f}")

    rf_pipe_full = make_rf_pipeline(k="all")
    rf_auc_all = cross_val_score(rf_pipe_full, X, y, cv=rskf,
                                 scoring="roc_auc", n_jobs=1)
    log(f"  {'RF Full':20s}  AUC = {rf_auc_all.mean():.4f} +/- {rf_auc_all.std():.4f}")

    # For stability plot
    lr30_auc = cross_val_score(make_lr_pipeline(k=30), X, y, cv=rskf,
                               scoring="roc_auc", n_jobs=1)
    lr_full_auc = cross_val_score(make_lr_pipeline(k="all"), X, y, cv=rskf,
                                  scoring="roc_auc", n_jobs=1)

    # =================================================================
    #  STEP 4  RESULTS TABLE
    # =================================================================
    banner("STEP 4 -- RESULTS TABLE")

    results_df = pd.DataFrame([
        {"Model": r["model"], "Features": r["feature_set"],
         "AUC": r["AUC_mean"], "Std": r["AUC_std"]}
        for r in results_rows
    ])
    results_df.to_csv("final_results_table.csv", index=False)
    log(results_df.to_string(index=False))
    log("\n  Saved: final_results_table.csv")

    # =================================================================
    #  STEP 5  MODEL COMPARISON CHART
    # =================================================================
    banner("STEP 5 -- MODEL COMPARISON CHART")

    fig, ax = plt.subplots(figsize=(10, 6))
    labels = [f"{r['Model']} - {r['Features']}" for _, r in results_df.iterrows()]
    aucs = results_df["AUC"].values
    stds = results_df["Std"].values
    best = int(np.argmax(aucs))
    colors = ["#F59E0B" if i == best else "#3B82F6" for i in range(len(aucs))]

    bars = ax.bar(labels, aucs, yerr=stds, color=colors, edgecolor="white",
                  width=0.6, linewidth=1.5, capsize=5, zorder=3)
    for bar, auc_val in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
                f"{auc_val:.2f}", ha="center", va="bottom", fontsize=12,
                fontweight="bold")

    ax.axhline(0.5, color="#9CA3AF", ls="--", lw=1, alpha=0.6, label="Random (0.50)")
    ax.set_ylabel("ROC-AUC (Nested CV)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Model - Feature Set", fontsize=13, fontweight="bold")
    ax.set_title("Corrected Model Performance (Nested Cross-Validation)\n"
                 "Feature selection inside CV folds -- no data leakage",
                 fontsize=14, fontweight="bold")
    ax.set_ylim([0, 1.15])
    ax.set_xticklabels(labels, fontsize=10, rotation=20, ha="right")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(axis="y", alpha=0.2, zorder=0)
    sns.despine(); fig.tight_layout()
    fig.savefig("model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    log("  Saved: model_comparison.png")

    # =================================================================
    #  STEP 6  ROC CURVES
    # =================================================================
    banner("STEP 6 -- ROC CURVES")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    lr_proba_full = cross_val_predict(
        make_lr_pipeline(k="all"), X, y, cv=skf, method="predict_proba")[:, 1]
    lr_proba_30 = cross_val_predict(
        make_lr_pipeline(k=30), X, y, cv=skf, method="predict_proba")[:, 1]
    rf_proba_full = cross_val_predict(
        make_rf_pipeline(k="all"), X, y, cv=skf, method="predict_proba")[:, 1]

    fig_roc, ax = plt.subplots(figsize=(8, 7.5))
    for label, proba, color, ls, lw in [
        ("LR L2 - Full",   lr_proba_full, "#2563EB", "-",  2.4),
        ("LR L2 - Top 30", lr_proba_30,   "#2563EB", "--", 1.8),
        ("RF - Full",       rf_proba_full, "#DC2626", "-",  2.4),
    ]:
        fpr, tpr, _ = roc_curve(y, proba)
        auc_val = roc_auc_score(y, proba)
        ax.plot(fpr, tpr, color=color, ls=ls, lw=lw,
                label=f"{label}  (AUC = {auc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.35, label="Random (0.500)")
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("ROC Curves -- PD vs Control\n"
                 "(Cross-Validated, Feature Selection inside CV)",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10, framealpha=0.92)
    ax.set_xlim([-0.02, 1.02]); ax.set_ylim([-0.02, 1.05])
    ax.grid(True, alpha=0.2); sns.despine()
    fig_roc.tight_layout()
    fig_roc.savefig("roc_curve_enhanced.png", dpi=300, bbox_inches="tight")
    plt.close(fig_roc)
    log("  Saved: roc_curve_enhanced.png")

    # =================================================================
    #  STEP 7  STABILITY BOXPLOT
    # =================================================================
    banner("STEP 7 -- STABILITY BOXPLOT")

    fig_stab, ax = plt.subplots(figsize=(9, 5.5))
    box_data = [lr_full_auc, lr30_auc, rf_auc_all]
    box_labels = ["LR - Full", "LR - Top 30", "RF - Full"]
    box_colors = ["#2563EB", "#60A5FA", "#DC2626"]

    bp = ax.boxplot(box_data, labels=box_labels, patch_artist=True, widths=0.45,
                    showmeans=True,
                    meanprops=dict(marker="D", markerfacecolor="white",
                                   markeredgecolor="black", markersize=7))
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color); patch.set_alpha(0.55)
    for i, (data, color) in enumerate(zip(box_data, box_colors), 1):
        jitter = np.random.normal(0, 0.04, size=len(data))
        ax.scatter(np.full_like(data, i) + jitter, data,
                   alpha=0.25, s=12, color=color, zorder=3)

    ax.set_ylabel("ROC-AUC", fontsize=13)
    ax.set_title(f"Model Stability -- {REPEATS}x{OUTER_FOLDS}-Fold Repeated CV\n"
                 f"(Feature selection inside CV, n = {n_samples})",
                 fontsize=14, fontweight="bold")
    ax.set_ylim([0.2, 1.1]); ax.grid(axis="y", alpha=0.2)
    for i, data in enumerate(box_data, 1):
        ax.text(i, np.mean(data) - 0.06, f"mean={np.mean(data):.3f}",
                ha="center", fontsize=10, fontweight="bold")
    sns.despine(); fig_stab.tight_layout()
    fig_stab.savefig("cv_stability.png", dpi=300, bbox_inches="tight")
    plt.close(fig_stab)
    log("  Saved: cv_stability.png")

    # =================================================================
    #  STEP 8  SHAP (on final model, no leakage)
    # =================================================================
    banner("STEP 8 -- SHAP ANALYSIS")
    log("  SHAP on final model fitted on ALL data (after evaluation).")
    log("  This explains the model, not its generalisation.\n")

    final_pipe = make_lr_pipeline(k=30)
    final_pipe.fit(X, y)

    scaler_f = final_pipe.named_steps["scaler"]
    selector_f = final_pipe.named_steps["select"]
    lr_f = final_pipe.named_steps["lr"]

    X_scaled = scaler_f.transform(X)
    X_sel = selector_f.transform(X_scaled)
    sel_mask = selector_f.get_support()
    sel_names = [feature_names[i] for i in range(n_features) if sel_mask[i]]
    clean_sel = [clean(n) for n in sel_names]

    explainer = shap.LinearExplainer(lr_f, X_sel,
                                     feature_perturbation="interventional")
    shap_vals = explainer.shap_values(X_sel)

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_rank = np.argsort(-mean_abs_shap)

    section("Top 20 biomarkers")
    log(f"\n  {'#':>3s}  {'Species':<40s} {'|SHAP|':>10s} {'Direction':>12s}")
    log("  " + "-" * 68)
    for rank, idx in enumerate(shap_rank[:TOP_N], 1):
        sp = clean_sel[idx]
        ms = mean_abs_shap[idx]
        d = "^ PD risk" if np.mean(shap_vals[:, idx]) > 0 else "v PD risk"
        log(f"  {rank:3d}  {sp:<40s} {ms:10.6f} {d:>12s}")

    # SHAP plots
    fig_shap = plt.figure(figsize=(12, 9))
    shap.summary_plot(
        shap_vals[:, shap_rank[:TOP_N]],
        features=X_sel[:, shap_rank[:TOP_N]],
        feature_names=[clean_sel[i] for i in shap_rank[:TOP_N]],
        max_display=TOP_N, show=False, plot_size=(12, 9))
    plt.title("SHAP Summary -- Top 20 Species\n"
              "(Feature selection inside CV pipeline)",
              fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("SHAP value (impact on PD prediction)", fontsize=12)
    plt.tight_layout()
    fig_shap.savefig("shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close(fig_shap)
    log("  Saved: shap_summary.png")

    fig_bar = plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_vals[:, shap_rank[:TOP_N]],
        features=X_sel[:, shap_rank[:TOP_N]],
        feature_names=[clean_sel[i] for i in shap_rank[:TOP_N]],
        max_display=TOP_N, plot_type="bar", show=False, plot_size=(10, 8))
    plt.title("Mean |SHAP| -- Top 20 Biomarkers",
              fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Mean |SHAP value|", fontsize=12)
    plt.tight_layout()
    fig_bar.savefig("shap_bar.png", dpi=300, bbox_inches="tight")
    plt.close(fig_bar)
    log("  Saved: shap_bar.png")

    # Feature importance CSV
    coefs = lr_f.coef_[0]
    fi = pd.DataFrame({
        "species": sel_names, "species_clean": clean_sel,
        "LR_coefficient": coefs, "LR_abs_coef": np.abs(coefs),
        "mean_abs_SHAP": mean_abs_shap,
    }).sort_values("mean_abs_SHAP", ascending=False)
    fi.to_csv("feature_importance.csv", index=False)
    log("  Saved: feature_importance.csv")

    # Dual-panel plot
    banner("STEP 9 -- FEATURE IMPORTANCE PLOT")
    fig_fi, axes = plt.subplots(1, 2, figsize=(16, 8))
    top_fi = fi.head(TOP_N)
    c_shap = ["#DC2626" if c > 0 else "#2563EB" for c in top_fi["LR_coefficient"]]

    axes[0].barh(range(TOP_N), top_fi["mean_abs_SHAP"].values,
                 color=c_shap, edgecolor="white", height=0.72)
    axes[0].set_yticks(range(TOP_N))
    axes[0].set_yticklabels(top_fi["species_clean"].values, fontsize=9.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean |SHAP value|", fontsize=12)
    axes[0].set_title("SHAP Importance -- Top 20", fontsize=13, fontweight="bold")
    axes[0].grid(axis="x", alpha=0.2)

    top_coef = fi.sort_values("LR_abs_coef", ascending=False).head(TOP_N)
    c_lr = ["#DC2626" if c > 0 else "#2563EB" for c in top_coef["LR_coefficient"]]
    axes[1].barh(range(TOP_N), top_coef["LR_coefficient"].values,
                 color=c_lr, edgecolor="white", height=0.72)
    axes[1].set_yticks(range(TOP_N))
    axes[1].set_yticklabels(top_coef["species_clean"].values, fontsize=9.5)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("LR Coefficient", fontsize=12)
    axes[1].set_title("LR Coefficients -- Top 20", fontsize=13, fontweight="bold")
    axes[1].axvline(0, color="black", lw=0.7, alpha=0.5)
    axes[1].grid(axis="x", alpha=0.2)

    from matplotlib.patches import Patch
    fig_fi.legend(handles=[
        Patch(facecolor="#DC2626", label="PD-enriched"),
        Patch(facecolor="#2563EB", label="Control-enriched"),
    ], loc="lower center", ncol=2, fontsize=12, bbox_to_anchor=(0.5, -0.01))
    fig_fi.suptitle("Gut Microbiome Biomarkers (corrected, no leakage)",
                    fontsize=15, fontweight="bold", y=1.02)
    sns.despine(); fig_fi.tight_layout()
    fig_fi.savefig("feature_importance_enhanced.png", dpi=300, bbox_inches="tight")
    plt.close(fig_fi)
    log("  Saved: feature_importance_enhanced.png")

    # =================================================================
    #  STEP 10  SAVE MODEL
    # =================================================================
    banner("STEP 10 -- SAVE FINAL MODEL")
    joblib.dump(final_pipe, "model_lr_final.pkl")
    log("  Saved: model_lr_final.pkl")

    # =================================================================
    #  INTERPRETATION
    # =================================================================
    banner("FINAL INTERPRETATION")

    best_row = max(results_rows, key=lambda r: r["AUC_mean"])
    log(f"""
  PREVIOUS AUC (~0.98): INFLATED by data leakage.
    Feature selection used ALL samples -> leaked test info.

  CORRECTED AUC ({best_row['AUC_mean']:.2f}): Honest estimate.
    SelectKBest inside Pipeline, nested CV, no leakage.

  Best model : {best_row['model']} with {best_row['feature_set']} features
  Best AUC   : {best_row['AUC_mean']:.4f} +/- {best_row['AUC_std']:.4f}
  Method     : Nested CV ({OUTER_FOLDS}-fold outer, {INNER_FOLDS}-fold inner)

  Corrected pipeline complete.
""")

    LOG.close()
    print("\n  Done. See corrected_results.txt for full log.")


if __name__ == "__main__":
    main()
