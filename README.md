# ANH–RH Co-Combustion ML Framework
## Step-by-Step Reproduction Instructions

**Title:** Machine Learning-Assisted Prediction of Slagging–Fouling Propensity and
Combustion Performance in Arecanut Husk–Rice Husk Blended Biofuels

**Author:** ArunKumar K. H., Department of Mechanical Engineering, CMR University, Karnataka, India

**Seed:** 42 (fixed throughout for full reproducibility)

---

## Repository Contents

| File | Description |
|------|-------------|
| `ANH_RH_model_code.py` | Main ML pipeline: data loading, XGBoost, RF, ANN training, cross-validation, Y-randomisation, RPM kinetics, all plots |
| `SHAP_analysis_notebook.py` | SHAP beeswarm (Fig. 7), interaction heatmap (Fig. 8), force plots (App. Fig. A2), bootstrap Table A2 |
| `ANH_RH_dataset_63rows.csv` | Complete 63-row feature matrix (7 blends × 3 temperatures × 3 replicates) |
| `FactSage_ANH_RH_config.txt` | FactSage 8.2 Equilib module input configuration for all 7 blends |
| `README.md` | This file |

---

## 1. System Requirements

| Component | Minimum | Tested Version |
|-----------|---------|----------------|
| Python | 3.9+ | 3.11.6 |
| scikit-learn | 1.3+ | 1.4.0 |
| XGBoost | 1.7+ | 2.0.3 |
| TensorFlow / Keras | 2.12+ | 2.14.0 |
| SHAP | 0.42+ | 0.44.0 |
| NumPy | 1.24+ | 1.26.2 |
| Pandas | 1.5+ | 2.1.4 |
| Matplotlib | 3.7+ | 3.8.2 |
| Seaborn | 0.12+ | 0.13.0 |
| SciPy | 1.10+ | 1.11.4 |
| FactSage | 8.2 (commercial) | 8.2 |

---

## 2. Installation

```bash
# Clone the repository
git clone https://github.com/[authors]/ANH-RH-ML-Slagging.git
cd ANH-RH-ML-Slagging

# Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate.bat       # Windows

# Install all Python dependencies
pip install numpy pandas scikit-learn xgboost tensorflow shap \
            matplotlib seaborn scipy
```

---

## 3. Data Description

File: `ANH_RH_dataset_63rows.csv`

**Structure:** 63 rows × 33 columns

| Column Group | Columns | Description |
|---|---|---|
| Identifiers | `Sample_ID`, `Blend_Label` | e.g. B0_900_1, B0 (RH) |
| Blend input | `ANH_pct` | ANH mass fraction (0–100%) |
| DTF condition | `DTF_Temp_C` | 900, 1100, or 1300 °C |
| Proximate (4) | `Moisture_pct`, `VM_pct`, `Ash_pct`, `FC_pct` | wt%, air-dried basis |
| Ultimate (5) | `C_pct`, `H_pct`, `N_pct`, `S_pct`, `O_pct` | wt% |
| Calorific value | `HHV_MJkg` | MJ kg⁻¹ (Dulong–Petit) |
| XRF oxides (8) | `SiO2_pct`, `K2O_pct`, `CaO_pct`, `Fe2O3_pct`, `Al2O3_pct`, `MgO_pct`, `Na2O_pct`, `P2O5_pct` | wt%, 815 °C ash basis |
| BET (2) | `SBET_m2g`, `dpore_nm` | m² g⁻¹; nm |
| Empirical targets (5) | `BA_ratio`, `FI`, `AI_kgGJ`, `Char_Burnout_pct`, `UBC_pct` | slagging/fouling/combustion |
| Thermo targets (4) | `DT_C`, `Melt_Frac_mol_pct_1100C`, `Viscosity_1100C_Pas`, `DFR` | from FactSage + experiment |

**Note on data structure:** Physicochemical features (proximate, ultimate, XRF, BET) are
fixed per blend and share identical values across the 9 rows (3 temperatures × 3 replicates)
belonging to each blend composition. This is a designed factorial experiment (7 × 3 × 3),
not 63 independent samples. See Section 2.6.5 of the manuscript.

---

## 4. Reproducing ML Results (Main Pipeline)

```bash
python ANH_RH_model_code.py
```

**What this script produces:**

| Output | Description | Manuscript reference |
|--------|-------------|----------------------|
| Console: model R², RMSE | Train/test metrics for all 9 targets × 3 models | Table 7 |
| Console: 10-fold CV R² | Stratified CV results | Table A4 |
| Console: Y-randomisation | Permutation p-value (n=200 permutations) | Section 2.6.4 |
| Console: RPM kinetics | Ea, ln A, ψ for all 7 blends | Table 5 |
| `parity_plots.png` | Measured vs predicted for B/A, FI, burnout | Fig. 3 |
| `learning_curves.png` | Train/val RMSE vs training set size | Fig. 5 |
| `SHAP_analysis.png` | Quick SHAP beeswarm + bar (single call) | Fig. 7 |
| `correlation_heatmap.png` | Pearson correlation matrix | App. Fig. A3 |

**Expected runtime:** ~10–25 minutes (CPU); ~4–8 minutes (GPU)

---

## 5. Reproducing SHAP Analysis

```bash
python SHAP_analysis_notebook.py
```

**What this script produces:**

| Output | Description | Manuscript reference |
|--------|-------------|----------------------|
| `Fig7_SHAP_importance.png` | Beeswarm + bootstrap bar with 95% CI | Fig. 7 |
| `Fig8_SHAP_interaction_heatmap.png` | K₂O × SiO₂ joint SHAP | Fig. 8 |
| `AppendixA2_SHAP_force_plots.png` | Force plots, top-3 slagging cases | App. Fig. A2 |
| `AppendixA2_SHAP_bootstrap_table.csv` | Feature importance with rank stability | App. Table A2 |

**Expected runtime:** ~15–30 minutes (100 bootstrap iterations × SHAP on training set)

---

## 6. Reproducing FactSage Thermodynamic Simulations

FactSage 8.2 is commercial software (GTT-Technologies / CRCT, Montreal).
A valid licence is required.

### Step-by-step instructions:

1. Open FactSage 8.2 → select the **Equilib** module.
2. Load databases: **FToxid** and **FactPS**
   (`File → Select Databases → check FToxid and FactPS`).
3. For each blend (B0 to B100), enter the normalised ash oxide composition
   from the `[ASH_COMPOSITIONS_wt%]` block in `FactSage_ANH_RH_config.txt`.
   - Each row must sum to 100 wt%; normalise if necessary.
4. Set temperature range: **900 to 1400 °C, 50 °C steps**.
5. Set atmosphere:
   - **Run A (Oxidising):** O₂ = 0.21 atm, P = 1 atm
   - **Run B (Reducing):** CO/CO₂ = 0.3, P = 1 atm
6. Enable **Urbain modified viscosity model** for slag viscosity output.
7. Export results as CSV using the column headers specified in
   `FactSage_ANH_RH_config.txt` (Section 8).
8. For uncertainty propagation (Fig. 9 error bands), run the six ±1σ
   perturbation cases specified in `[UNCERTAINTY_RUNS]`.

**Expected outputs:**
- `FactSage_melt_fraction_vs_T_all_blends.csv` → Fig. 9a
- `FactSage_phase_assemblage_1100C_mol%.csv` → Table 8
- `FactSage_liquidus_T_vs_blend_ratio.csv` → Fig. 9b
- `FactSage_slag_viscosity_Urbain_1100C.csv` → Table 9

**Key result to verify:** The ternary phase K₂Ca(SiO₃)₂ should appear at
blend compositions B20–B100 with solidus ~980 °C (see Table 8 and Section 3.6).

---

## 7. Numerical Results Expected

| Metric | Expected Value | Manuscript Reference |
|--------|---------------|----------------------|
| XGBoost R² — slagging index (B/A) | 0.981 | Table 7 |
| XGBoost R² — char burnout | 0.988 | Table 7 |
| 10-fold CV R² — slagging index | 0.968 ± 0.014 | Table A4 |
| Interpolation R² — B50, B80 withheld | 0.953–0.961 | Section 2.6.4 |
| Y-randomisation p-value | < 0.001 | Section 2.6.4 |
| Permuted-label R² (mean ± SD) | 0.031 ± 0.024 | Section 2.6.4 |
| RPM Ea at B40 | 78.6 ± 1.7 kJ mol⁻¹ | Table 5 |
| RPM RMSE vs SCM ratio at B40 | 2.4× | Table 6 |
| FactSage–experimental DT RMSD | 48 °C | Section 3.7 |
| Top SHAP feature | K₂O (97/100 bootstrap) | App. Table A2 |
| B40 optimal B/A | 0.20 | Table 3 |

---

## 8. Known Limitations

- The dataset has **63 rows** (7 blends × 3 temperatures × 3 replicates).
  The 18-feature-to-63-row ratio (3.5:1) is below the conventional 10:1 guideline.
  Regularisation (XGBoost L1/L2) mitigates but does not eliminate overfitting risk.
  See Section 2.6.5 of the manuscript.

- Interpolation validation (B50, B80) is **not** equivalent to true external validation
  from an independent geographic source. See Section 2.6.5 for the planned next phase.

- FactSage 8.2 assumes **thermodynamic equilibrium**. Real combustion is kinetically
  controlled. Apply the non-equilibrium correction factor ζ for short-residence-time
  comparisons: ζ = 0.72 (DTF), 0.85 (PF), 1.18 (CFB). See Section 4.5.

---

## 9. Citation

If you use this code or dataset, please cite:

> ArunKumar K. H. (2026). Machine Learning-Assisted Prediction of Slagging–Fouling
> Propensity and Combustion Performance in Arecanut Husk–Rice Husk Blended Biofuels:
> ANN, XGBoost, and Thermodynamic Equilibrium Modelling.
> *[Journal name, volume, pages]*. DOI: [to be assigned]

---

## 10. Contact

ArunKumar K. H.
Department of Mechanical Engineering, CMR University, Karnataka, India
Email: arun.k@cmr.edu.in
ORCID: 0000-0002-7971-0501

---

## 11. Licence

This repository is released for academic and non-commercial use.
Data and code are provided as-is with no warranty of fitness for any purpose.
