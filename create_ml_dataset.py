"""
=============================================================================
  CREATE MACHINE LEARNING DATASET FOR PARKINSON'S DISEASE CLASSIFICATION
  Input:  metaphlan_taxonomic_profiles.tsv  +  metadata_phyloseq_SHANGHAI.csv
  Output: final_dataset.csv  (all taxonomic levels)
          final_dataset_species.csv  (species-level features only)
=============================================================================
"""

import pandas as pd
import numpy as np
import os

# ─── Working directory ───────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

# ─── STEP 1: Load the taxonomic file (TSV) ──────────────────────────────────
print("=" * 70)
print("STEP 1: Loading taxonomic profiles …")
taxo = pd.read_csv("metaphlan_taxonomic_profiles.tsv", sep="\t")
taxo_col = taxo.columns[0]           # actual name may have trailing space
print(f"  Shape          : {taxo.shape}")
print(f"  Taxonomy column: {repr(taxo_col)}")

# ─── STEP 2: Clean the taxonomy column ──────────────────────────────────────
print("\nSTEP 2: Cleaning taxonomy (keeping last level after '|') …")
taxo[taxo_col] = taxo[taxo_col].astype(str).apply(lambda x: x.split("|")[-1])
print(f"  Example taxa   : {taxo[taxo_col].head(3).tolist()}")

# ─── STEP 3: Transpose – rows = samples, columns = bacteria ─────────────────
print("\nSTEP 3: Transposing (samples → rows, bacteria → columns) …")
taxo = taxo.set_index(taxo_col).T
taxo.index.name = None
print(f"  Transposed shape: {taxo.shape}")

# ─── STEP 4: Clean sample names ─────────────────────────────────────────────
print("\nSTEP 4: Cleaning sample names …")
taxo.index = taxo.index.str.replace("_taxonomic_profile", "", regex=False)
taxo = taxo.reset_index().rename(columns={"index": "Run"})
print(f"  Sample names (first 5): {taxo['Run'].head().tolist()}")

# ─── STEP 5: Load metadata ──────────────────────────────────────────────────
print("\nSTEP 5: Loading metadata …")
meta = pd.read_csv("metadata_phyloseq_SHANGHAI.csv")
print(f"  Metadata columns: {meta.columns.tolist()}")
print(f"  Metadata shape  : {meta.shape}")
meta_slim = meta[["Run", "PD"]].copy()
print(f"  PD distribution :")
print(f"    Yes (PD)     : {(meta_slim['PD'] == 'Yes').sum()}")
print(f"    No  (Healthy): {(meta_slim['PD'] == 'No').sum()}")

# ─── STEP 6: Convert PD labels to 0/1 ───────────────────────────────────────
print("\nSTEP 6: Converting PD labels → 0/1 …")
meta_slim["PD"] = meta_slim["PD"].map({"Yes": 1, "No": 0})
print(f"  Label counts: 0→{(meta_slim['PD']==0).sum()}, 1→{(meta_slim['PD']==1).sum()}")

# ─── STEP 7: Merge by Run ───────────────────────────────────────────────────
print("\nSTEP 7: Attempting inner merge on 'Run' …")
merged = pd.merge(taxo, meta_slim, on="Run", how="inner")
print(f"  Merged shape: {merged.shape}")

if merged.shape[0] == 0:
    print("\n" + "!" * 70)
    print("  ⚠  No matching samples found via 'Run'.")
    print("  The taxonomic file uses internal lab IDs (e.g. PDC001_S197_L003)")
    print("  while the metadata uses SRA accession numbers (e.g. SRR10983090).")
    print("")
    print("  → FALLBACK: infer labels from sample‑name prefix.")
    print("    PDC* = Control (PD=0)   |   PDL* = Parkinson's Disease (PD=1)")
    print("!" * 70)

    # Filter to PD‑relevant samples
    pd_mask = taxo["Run"].str.startswith("PDC") | taxo["Run"].str.startswith("PDL")
    merged = taxo.loc[pd_mask].copy()

    # Assign labels
    merged["PD"] = merged["Run"].apply(lambda x: 0 if x.startswith("PDC") else 1)
    print(f"\n  PD‑relevant samples: {merged.shape[0]}")
    print(f"    PD=0 (Control)  : {(merged['PD'] == 0).sum()}")
    print(f"    PD=1 (Parkinson): {(merged['PD'] == 1).sum()}")

# ─── STEP 8: Clean the dataset ──────────────────────────────────────────────
print("\nSTEP 8: Cleaning dataset …")

feature_cols = [c for c in merged.columns if c not in ("Run", "PD")]

# Convert all features to numeric
for col in feature_cols:
    merged[col] = pd.to_numeric(merged[col], errors="coerce")

# Remove Run column, move PD to last
merged.drop(columns=["Run"], inplace=True)
pd_col = merged.pop("PD")
merged["PD"] = pd_col

# Remove 'UNKNOWN' column
if "UNKNOWN" in merged.columns:
    merged.drop(columns=["UNKNOWN"], inplace=True)
    print("  Removed 'UNKNOWN' column")

# Drop all-zero columns
feature_cols = [c for c in merged.columns if c != "PD"]
zero_cols = [c for c in feature_cols if merged[c].sum() == 0]
if zero_cols:
    merged.drop(columns=zero_cols, inplace=True)
    print(f"  Dropped {len(zero_cols)} all‑zero feature columns")

# Drop rows with NaN
before = merged.shape[0]
merged.dropna(inplace=True)
dropped = before - merged.shape[0]
if dropped > 0:
    print(f"  Dropped {dropped} rows with missing values")

# Ensure all features are numeric (final check)
feature_cols = [c for c in merged.columns if c != "PD"]
assert merged[feature_cols].apply(pd.to_numeric, errors="coerce").notna().all().all(), \
    "Some features are not numeric!"

# ─── STEP 9: Save final_dataset.csv (all taxonomic levels) ──────────────────
output_all = os.path.join(SCRIPT_DIR, "final_dataset.csv")
merged.to_csv(output_all, index=False)
print(f"\nSTEP 9: Saved → final_dataset.csv")

# ─── BONUS: Species‑level only dataset ──────────────────────────────────────
species_cols = [c for c in merged.columns if c.startswith("s__")]
if species_cols:
    species_df = merged[species_cols + ["PD"]].copy()
    # drop all-zero species columns
    zero_sp = [c for c in species_cols if species_df[c].sum() == 0]
    if zero_sp:
        species_df.drop(columns=zero_sp, inplace=True)
    
    output_sp = os.path.join(SCRIPT_DIR, "final_dataset_species.csv")
    species_df.to_csv(output_sp, index=False)
    print(f"  Also saved → final_dataset_species.csv (species‑level only)")
    print(f"    Shape: {species_df.shape}")
else:
    print("  (No species‑level columns found – skipping species‑only file)")

# ─── Summary ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("FINAL DATASET SUMMARY  (final_dataset.csv)")
print("=" * 70)
print(f"  Shape            : {merged.shape}")
print(f"  Samples          : {merged.shape[0]}")
print(f"  Features         : {merged.shape[1] - 1}")
print(f"  Label column     : PD")
print(f"    0 (Healthy)    : {(merged['PD'] == 0).sum()}")
print(f"    1 (Parkinson's): {(merged['PD'] == 1).sum()}")
print(f"  Missing values   : {merged.isna().sum().sum()}")
print(f"  All numeric      : True")

print(f"\n  Preview (first 5 rows, first 6 columns + PD):")
preview_cols = list(merged.columns[:6]) + ["PD"]
print(merged[preview_cols].head().to_string(index=False))
print("=" * 70)
print("\n✅ Dataset is ready for ML classification of Parkinson's Disease!")
