#!/usr/bin/env python3
"""
Streamlit Dashboard -- PD Microbiome ML Classification (Corrected)
Run: streamlit run streamlit_app.py
"""

import os
import pandas as pd
import streamlit as st

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# --- Page config ---
st.set_page_config(
    page_title="PD Microbiome ML Dashboard",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CSS ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: 800; color: #1E40AF;
        text-align: center; padding: 0.5rem 0 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem; color: #6B7280;
        text-align: center; margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #EFF6FF, #DBEAFE);
        border-radius: 12px; padding: 1.2rem; text-align: center;
        border: 1px solid #BFDBFE;
    }
    .metric-value { font-size: 2rem; font-weight: 800; color: #1E40AF; }
    .metric-label { font-size: 0.85rem; color: #6B7280; margin-top: 0.3rem; }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1E3A5F 0%, #0F172A 100%);
    }
    div[data-testid="stSidebar"] * { color: #E2E8F0 !important; }
</style>
""", unsafe_allow_html=True)


# --- Sidebar ---
with st.sidebar:
    st.markdown("## 🧬 PD Microbiome ML")
    st.markdown("---")
    st.markdown("**Dataset:** Shanghai Cohort")
    st.markdown("**Samples:** 77 (16 PD / 61 Ctrl)")
    st.markdown("**Features:** 305 species -> 180 filtered")
    st.markdown("---")

    view = st.radio(
        "Dashboard View",
        ["Overview", "Model Performance", "Biological Insights"],
        index=0,
    )

    st.markdown("---")
    st.markdown("**Methodology:**")
    st.markdown("- Prevalence filter >= 5%")
    st.markdown("- Log10 + pseudo-count")
    st.markdown("- Balanced class weights")
    st.markdown("- Nested CV (5-fold outer, 3-fold inner)")
    st.markdown("- SelectKBest inside Pipeline")
    st.markdown("---")
    st.caption("Corrected pipeline -- no data leakage")


# --- Load data ---
@st.cache_data
def load_feature_importance():
    path = os.path.join(SCRIPT_DIR, "feature_importance.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

@st.cache_data
def load_results_table():
    path = os.path.join(SCRIPT_DIR, "final_results_table.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

fi = load_feature_importance()
results = load_results_table()


# =============================================================
#  VIEW: Overview
# =============================================================
if view == "Overview":
    st.markdown(
        '<div class="main-header">Gut Microbiome-Based Parkinson\'s Prediction</div>',
        unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Machine learning classification using '
        'species-level relative abundances from MetaPhlAn</div>',
        unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
**What is the problem?**
Parkinson's disease (PD) affects millions worldwide, but diagnosis typically occurs
after significant neurodegeneration has already taken place. Earlier biomarkers are
urgently needed.

**Why does the gut microbiome matter?**
Emerging evidence links the gut-brain axis to PD. Changes in microbial composition
-- loss of short-chain fatty acid (SCFA) producers and enrichment of pro-inflammatory
species -- may precede motor symptoms by years. This makes the gut microbiome a
promising, non-invasive window for early detection.
    """)

    st.markdown("---")

    # Dataset summary
    st.subheader("Dataset Summary")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Samples", "77")
    with col2:
        st.metric("Species (after filtering)", "180")
    with col3:
        st.metric("Class Balance", "16 PD / 61 Control")

    st.caption(
        "Species present in fewer than 5% of samples were removed. "
        "Abundances were log10-transformed with pseudocount 1e-6. "
        "Class imbalance handled via balanced class weights."
    )

    st.markdown("---")

    # Results at a glance
    st.subheader("Results at a Glance")
    if results is not None:
        st.dataframe(results, use_container_width=True, hide_index=True)

    st.warning(
        "**Disclaimer:** Model performance is estimated using nested "
        "cross-validation due to limited dataset size (n=77). "
        "Results are indicative and not clinical-grade. "
        "External validation on an independent cohort is required."
    )


# =============================================================
#  VIEW: Model Performance
# =============================================================
elif view == "Model Performance":
    st.markdown(
        '<div class="main-header">Model Performance</div>',
        unsafe_allow_html=True)
    st.markdown("---")

    # Disclaimer
    st.warning(
        "**Disclaimer:** Model performance is estimated using nested "
        "cross-validation due to limited dataset size. "
        "Results are indicative, not clinical-grade."
    )

    # Chart
    img_path = os.path.join(SCRIPT_DIR, "model_comparison.png")
    if os.path.exists(img_path):
        st.image(img_path, caption="Model Performance (Nested CV, error bars = 1 SD)")

    st.markdown("---")

    # Highlight best model
    if results is not None:
        best_idx = results["AUC"].idxmax()
        best = results.loc[best_idx]
        st.info(
            f"**Best model: {best['Model']} with {best['Features']} features** "
            f"achieved AUC = {best['AUC']:.2f} +/- {best['Std']:.2f} "
            f"(nested cross-validation).\n\n"
            f"Performance estimated using nested CV to avoid overfitting."
        )

    st.markdown("---")

    st.subheader("Key Observations")
    st.markdown("""
- **Feature selection inside CV prevents leakage.** When SelectKBest is applied
  within the training folds only, the inflated AUC (~0.98) from the old pipeline
  drops to a realistic ~0.75.
- **Full feature set performs best.** Unlike the leaky pipeline, the corrected
  evaluation shows that aggressive feature reduction (to 20-30) can *hurt* rather
  than help when selection is honest.
- **Logistic regression outperforms Random Forest** on this compositional
  microbiome dataset, consistent with the Nature Communications meta-analysis.
    """)

    # ROC curve
    roc_path = os.path.join(SCRIPT_DIR, "roc_curve_enhanced.png")
    if os.path.exists(roc_path):
        st.markdown("---")
        st.subheader("ROC Curves")
        st.image(roc_path, caption="Cross-validated ROC curves (feature selection inside CV)")

    # Stability
    stab_path = os.path.join(SCRIPT_DIR, "cv_stability.png")
    if os.path.exists(stab_path):
        st.markdown("---")
        st.subheader("Model Stability (10x5-fold Repeated CV)")
        st.image(stab_path)


# =============================================================
#  VIEW: Biological Insights
# =============================================================
elif view == "Biological Insights":
    st.markdown(
        '<div class="main-header">Biological Insights</div>',
        unsafe_allow_html=True)
    st.markdown("---")

    st.subheader("Top Microbial Biomarkers")

    st.markdown("""
SHAP analysis (LinearExplainer) identified the species whose abundances
most strongly drive the model's predictions. Features are ranked by mean
absolute SHAP value, which measures each species' average impact on the
predicted PD probability.
    """)

    if fi is not None:
        # Clean table
        display_fi = fi.head(20)[
            ["species_clean", "mean_abs_SHAP", "LR_coefficient"]
        ].copy()
        display_fi.columns = ["Species", "SHAP Importance", "LR Coefficient"]
        display_fi["Direction"] = display_fi["LR Coefficient"].apply(
            lambda x: "PD-enriched" if x > 0 else "Control-enriched"
        )
        display_fi = display_fi.reset_index(drop=True)
        display_fi.index = display_fi.index + 1
        st.dataframe(display_fi, use_container_width=True)

        st.markdown("---")

        # PD-enriched vs Control-enriched
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("PD-Enriched Species")
            st.caption("Higher abundance associated with Parkinson's Disease")
            pd_sp = fi[fi["LR_coefficient"] > 0].head(10)[
                ["species_clean", "mean_abs_SHAP"]
            ].copy()
            pd_sp.columns = ["Species", "|SHAP|"]
            pd_sp = pd_sp.reset_index(drop=True)
            pd_sp.index = pd_sp.index + 1
            st.dataframe(pd_sp, use_container_width=True)

        with col2:
            st.subheader("Control-Enriched Species")
            st.caption("Depleted in PD -- protective/commensal bacteria")
            ctrl_sp = fi[fi["LR_coefficient"] < 0].head(10)[
                ["species_clean", "mean_abs_SHAP"]
            ].copy()
            ctrl_sp.columns = ["Species", "|SHAP|"]
            ctrl_sp = ctrl_sp.reset_index(drop=True)
            ctrl_sp.index = ctrl_sp.index + 1
            st.dataframe(ctrl_sp, use_container_width=True)

        st.markdown("---")

        # Interpretation
        st.subheader("Biological Interpretation")
        st.markdown("""
The patterns are consistent with published PD microbiome literature:

- **PD-enriched species** tend to be pro-inflammatory or bile-acid-associated
  (e.g., *Alistipes*, *Oscillibacter*, *Veillonella*), supporting the
  gut-inflammation-neurodegeneration axis hypothesis.

- **Control-enriched species** include SCFA-producing commensals
  (e.g., *Bacteroides*, *Clostridium leptum*, *Bifidobacterium*),
  whose depletion in PD may reduce intestinal barrier integrity.

These findings align with the Nature Communications meta-analysis methodology
and support the biological plausibility of a microbiome-based PD classifier.
        """)

    else:
        st.warning("feature_importance.csv not found. Run pd_corrected_pipeline.py first.")

    # SHAP plots
    st.markdown("---")
    st.subheader("SHAP Explainability Plots")

    col1, col2 = st.columns(2)

    with col1:
        shap_sum = os.path.join(SCRIPT_DIR, "shap_summary.png")
        if os.path.exists(shap_sum):
            st.image(shap_sum, caption="SHAP Beeswarm -- each dot is a sample")

    with col2:
        shap_bar = os.path.join(SCRIPT_DIR, "shap_bar.png")
        if os.path.exists(shap_bar):
            st.image(shap_bar, caption="Mean |SHAP| -- global feature importance")

    st.warning(
        "**Disclaimer:** Model performance is estimated using cross-validation "
        "due to limited dataset size. Results are indicative, not clinical-grade."
    )


# --- Footer ---
st.markdown("---")
st.caption(
    "PD Microbiome ML Analysis | Corrected Pipeline (no data leakage) | "
    "Nested CV | Nature Communications Methodology | Shanghai Cohort"
)
