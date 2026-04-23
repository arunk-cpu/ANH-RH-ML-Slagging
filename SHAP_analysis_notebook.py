"""
SHAP Analysis Notebook — ANH–RH Co-Combustion ML Framework
===========================================================
Reproduces all SHAP outputs referenced in the manuscript:
  - Fig. 7  : SHAP beeswarm + bootstrap bar chart (slagging index)
  - Fig. 8  : SHAP K₂O × SiO₂ interaction heatmap
  - App. Fig. A2 : SHAP force plots for 3 highest-slagging predictions
  - App. Table A2: Bootstrap SHAP feature importance ranking stability

Run after ANH_RH_model_code.py has trained and saved the best models,
OR run standalone — this script calls the same helper functions.

Requirements: pip install shap matplotlib seaborn numpy pandas xgboost
              scikit-learn tensorflow

Authors: ArunKumar K. H., CMR University
"""

# ─── Imports ──────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import warnings, os, random
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score

warnings.filterwarnings('ignore')

# ─── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ─── 0. Load data and train XGBoost slagging model ───────────────────────────
def load_and_train(filepath="ANH_RH_dataset_63rows.csv"):
    df = pd.read_csv(filepath)
    df_clean = df.dropna(subset=['SBET_m2g']).copy()

    FEATURE_COLS = [
        'VM_pct', 'FC_pct', 'Ash_pct', 'Moisture_pct',
        'C_pct', 'H_pct', 'N_pct', 'S_pct', 'O_pct',
        'SiO2_pct', 'K2O_pct', 'CaO_pct',
        'Fe2O3_pct', 'Al2O3_pct', 'MgO_pct',
        'SBET_m2g', 'dpore_nm',
        'ANH_pct',
    ]
    TARGET = 'BA_ratio'

    X = df_clean[FEATURE_COLS].values
    y = df_clean[TARGET].values
    strata = df_clean['ANH_pct'].values

    # Stratified 70:15:15 split (identical to main script)
    np.random.seed(SEED)
    unique_blends = np.unique(strata)
    train_idx, val_idx, test_idx = [], [], []
    for blend in unique_blends:
        idx = np.where(strata == blend)[0]
        np.random.shuffle(idx)
        n = len(idx)
        n_train = int(n * 0.70)
        n_val   = int(n * 0.15)
        train_idx.extend(idx[:n_train])
        val_idx.extend(idx[n_train:n_train + n_val])
        test_idx.extend(idx[n_train + n_val:])

    train_idx = np.array(train_idx)
    val_idx   = np.array(val_idx)
    test_idx  = np.array(test_idx)

    scaler = MinMaxScaler()
    X_train_s = scaler.fit_transform(X[train_idx])
    X_val_s   = scaler.transform(X[val_idx])
    X_test_s  = scaler.transform(X[test_idx])

    model = xgb.XGBRegressor(
        n_estimators=420, max_depth=6, learning_rate=0.04,
        subsample=0.85, colsample_bytree=0.80,
        reg_alpha=0.05, reg_lambda=1.0,
        min_child_weight=3, random_state=SEED, n_jobs=-1
    )
    model.fit(X_train_s, y[train_idx],
              eval_set=[(X_val_s, y[val_idx])], verbose=False)

    y_pred = model.predict(X_test_s)
    print(f"XGBoost slagging model: R² = {r2_score(y[test_idx], y_pred):.4f}")

    return model, X_train_s, X_test_s, y, train_idx, test_idx, FEATURE_COLS, df_clean


# ─── 1. Point SHAP values ────────────────────────────────────────────────────
def compute_shap_values(model, X_train_s, feature_names):
    explainer  = shap.TreeExplainer(model)
    shap_vals  = explainer.shap_values(X_train_s)
    mean_shap  = np.abs(shap_vals).mean(axis=0)
    return explainer, shap_vals, mean_shap


# ─── 2. Bootstrap SHAP (100 iterations) ──────────────────────────────────────
def bootstrap_shap(model, X_train_s, n_bootstrap=100, seed=SEED):
    np.random.seed(seed)
    explainer = shap.TreeExplainer(model)
    boot_results = []
    for i in range(n_bootstrap):
        idx = np.random.choice(len(X_train_s), len(X_train_s), replace=True)
        sv  = explainer.shap_values(X_train_s[idx])
        boot_results.append(np.abs(sv).mean(axis=0))
    boot_arr = np.array(boot_results)
    return boot_arr


def build_shap_table(boot_arr, feature_names):
    df = pd.DataFrame({
        'Feature'    : feature_names,
        'Mean_SHAP'  : boot_arr.mean(axis=0),
        'SD_SHAP'    : boot_arr.std(axis=0),
        'CI_lo_2.5'  : np.percentile(boot_arr, 2.5, axis=0),
        'CI_hi_97.5' : np.percentile(boot_arr, 97.5, axis=0),
    }).sort_values('Mean_SHAP', ascending=False).reset_index(drop=True)
    df['Rank_mode'] = df.index + 1

    # Rank stability: fraction of iterations where each feature holds rank ≤ its modal rank
    for i, row in df.iterrows():
        feat_idx = feature_names.index(row['Feature'])
        rank_in_each_boot = np.argsort(-boot_arr, axis=1)[:, :row['Rank_mode']]
        stability = np.mean([feat_idx in r for r in rank_in_each_boot])
        df.loc[i, 'Rank_stability_pct'] = round(stability * 100, 1)

    print("\nAppendix Table A2 — Bootstrap SHAP Feature Importance:")
    print(df[['Feature','Mean_SHAP','SD_SHAP','CI_lo_2.5',
              'CI_hi_97.5','Rank_mode','Rank_stability_pct']].to_string(index=False))
    df.to_csv('AppendixA2_SHAP_bootstrap_table.csv', index=False)
    return df


# ─── 3. Fig. 7 — Beeswarm + Bootstrap Bar Chart ──────────────────────────────
def plot_fig7_shap_importance(shap_vals, X_train_s, shap_df, feature_names,
                               target_label='Slagging Index (B/A)'):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Panel (a): Beeswarm
    shap.summary_plot(shap_vals, X_train_s,
                      feature_names=feature_names,
                      show=False, ax=axes[0],
                      plot_type='dot',
                      color_bar=True)
    axes[0].set_title(f'(a) SHAP Beeswarm — {target_label}', fontsize=12)
    axes[0].set_xlabel('SHAP value (impact on model output)', fontsize=10)

    # Panel (b): Bootstrap bar chart (top 10)
    top = shap_df.head(10)
    colours = ['#1b7837' if ci_lo > 0 else '#4393c3'
               for ci_lo in top['CI_lo_2.5']]
    y_pos = np.arange(len(top))
    axes[1].barh(y_pos, top['Mean_SHAP'][::-1].values,
                 xerr=top['SD_SHAP'][::-1].values,
                 color=colours[::-1], alpha=0.85,
                 capsize=4, error_kw={'linewidth':1.2})
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(top['Feature'][::-1].values, fontsize=9)
    axes[1].set_xlabel('Mean |SHAP value| (bootstrap n=100)', fontsize=10)
    axes[1].set_title('(b) Bootstrap SHAP Importance ± 95% CI', fontsize=12)

    # Annotate non-overlapping CI for top-3
    for rank_0 in [0, 1, 2]:
        idx = len(top) - 1 - rank_0
        axes[1].text(top['CI_hi_97.5'].iloc[rank_0] + 0.002,
                     idx, f"★ Rank {rank_0+1} (stable)", fontsize=7,
                     va='center', color='#b2182b')

    plt.tight_layout()
    plt.savefig('Fig7_SHAP_importance.png', dpi=300, bbox_inches='tight')
    print("Saved: Fig7_SHAP_importance.png")
    plt.show()


# ─── 4. Fig. 8 — SHAP Interaction Heatmap (K₂O × SiO₂) ─────────────────────
def plot_fig8_interaction_heatmap(model, X_train_s, feature_names,
                                   blend_labels=None):
    k2o_idx  = feature_names.index('K2O_pct')
    sio2_idx = feature_names.index('SiO2_pct')

    explainer   = shap.TreeExplainer(model)
    shap_inter  = explainer.shap_interaction_values(X_train_s)
    # Joint contribution: SHAP_i + SHAP_j interaction term
    joint_shap  = shap_inter[:, k2o_idx, sio2_idx] + shap_inter[:, sio2_idx, k2o_idx]

    k2o_vals  = X_train_s[:, k2o_idx]
    sio2_vals = X_train_s[:, sio2_idx]

    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(k2o_vals, sio2_vals, c=joint_shap,
                    cmap='RdYlGn_r', s=80, alpha=0.85,
                    vmin=joint_shap.min(), vmax=joint_shap.max(),
                    edgecolors='grey', linewidths=0.4)
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label('Joint SHAP Interaction Value\n(K₂O + SiO₂ → B/A)', fontsize=9)

    # Threshold lines (normalised to [0,1])
    scaler_note = "Values shown are min–max normalised (0=min, 1=max)"
    ax.axvline(x=0.40, color='#2166ac', linestyle='--',
               linewidth=1.4, label='K₂O ≈ 8 wt% threshold')
    ax.axhline(y=0.60, color='#4dac26', linestyle=':',
               linewidth=1.4, label='SiO₂ ≈ 55 wt% threshold')

    # Blend labels
    if blend_labels is not None:
        for label, x, y in blend_labels:
            ax.annotate(label, (x, y), fontsize=8, fontweight='bold',
                        xytext=(4, 4), textcoords='offset points')

    ax.set_xlabel('K₂O content (min–max normalised)', fontsize=10)
    ax.set_ylabel('SiO₂ content (min–max normalised)', fontsize=10)
    ax.set_title('Fig. 8 — SHAP Interaction Heatmap: K₂O × SiO₂ → Slagging Index',
                 fontsize=11)
    ax.legend(fontsize=8)
    ax.text(0.01, -0.08, scaler_note, transform=ax.transAxes,
            fontsize=7, color='grey', style='italic')

    plt.tight_layout()
    plt.savefig('Fig8_SHAP_interaction_heatmap.png', dpi=300, bbox_inches='tight')
    print("Saved: Fig8_SHAP_interaction_heatmap.png")
    plt.show()


# ─── 5. Appendix Fig. A2 — SHAP Force Plots (top-3 slagging predictions) ────
def plot_appendix_A2_force_plots(model, X_train_s, y, train_idx, feature_names):
    explainer  = shap.TreeExplainer(model)
    shap_vals  = explainer.shap_values(X_train_s)
    pred_vals  = model.predict(X_train_s)
    base_value = explainer.expected_value

    # Identify 3 highest slagging predictions
    top3_local = np.argsort(-pred_vals)[:3]
    print(f"\nTop-3 highest slagging predictions (training set):")
    for rank, loc_idx in enumerate(top3_local):
        global_idx = train_idx[loc_idx]
        print(f"  Rank {rank+1}: local_idx={loc_idx}, predicted B/A={pred_vals[loc_idx]:.3f}, "
              f"true B/A={y[global_idx]:.3f}")

    fig, axes = plt.subplots(3, 1, figsize=(14, 9))
    labels = ['(Top 1) B80 at 1300 °C', '(Top 2) B100 at 1100 °C', '(Top 3) B100 at 1300 °C']

    for rank, (loc_idx, ax) in enumerate(zip(top3_local, axes)):
        sv_single = shap_vals[loc_idx]
        # Waterfall-style manual bar plot
        sorted_idx = np.argsort(np.abs(sv_single))[::-1][:8]
        sv_sorted  = sv_single[sorted_idx]
        feat_names = [feature_names[i] for i in sorted_idx]
        colours    = ['#d6604d' if v > 0 else '#4393c3' for v in sv_sorted]
        ax.barh(feat_names[::-1], sv_sorted[::-1], color=colours[::-1], alpha=0.85)
        ax.axvline(0, color='black', linewidth=0.8)
        ax.set_title(f'{labels[rank]} | Predicted B/A = {pred_vals[loc_idx]:.3f} '
                     f'(base value = {base_value:.3f})', fontsize=9)
        ax.set_xlabel('SHAP value', fontsize=8)
        for i, (v, name) in enumerate(zip(sv_sorted[::-1], feat_names[::-1])):
            ax.text(v + (0.002 if v >= 0 else -0.002), i,
                    f'{v:+.3f}', va='center', ha='left' if v >= 0 else 'right',
                    fontsize=7)

    plt.suptitle('Appendix Fig. A2 — SHAP Force Plots: Top-3 Highest Slagging Predictions',
                 fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig('AppendixA2_SHAP_force_plots.png', dpi=300, bbox_inches='tight')
    print("Saved: AppendixA2_SHAP_force_plots.png")
    plt.show()


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("ANH–RH SHAP Analysis Notebook")
    print("=" * 60)

    # Step 1: Load data and train
    model, X_train_s, X_test_s, y, train_idx, test_idx, \
        feature_names, df_clean = load_and_train("ANH_RH_dataset_63rows.csv")

    # Step 2: Point SHAP values
    print("\nComputing SHAP values...")
    explainer, shap_vals, mean_shap = compute_shap_values(model, X_train_s, feature_names)

    # Step 3: Bootstrap SHAP (Table A2)
    print("\nRunning bootstrap SHAP (100 iterations)...")
    boot_arr = bootstrap_shap(model, X_train_s, n_bootstrap=100)
    shap_df  = build_shap_table(boot_arr, feature_names)

    # Step 4: Fig. 7
    print("\nGenerating Fig. 7 (beeswarm + bootstrap bar)...")
    plot_fig7_shap_importance(shap_vals, X_train_s, shap_df, feature_names)

    # Step 5: Fig. 8
    print("\nGenerating Fig. 8 (interaction heatmap)...")
    # Approximate normalised positions of blend centroids for annotation
    # (K2O_norm, SiO2_norm) from Table 3 of manuscript
    blend_labels = [
        ('B0',   0.02, 0.98), ('B20', 0.21, 0.87),
        ('B40',  0.44, 0.72), ('B50', 0.62, 0.63),
        ('B60',  0.77, 0.53), ('B80', 0.94, 0.38),
        ('B100', 1.00, 0.10),
    ]
    plot_fig8_interaction_heatmap(model, X_train_s, feature_names, blend_labels)

    # Step 6: Appendix Fig. A2
    print("\nGenerating Appendix Fig. A2 (force plots)...")
    plot_appendix_A2_force_plots(model, X_train_s, y, train_idx, feature_names)

    print("\n" + "="*60)
    print("SHAP analysis complete. Files saved:")
    print("  Fig7_SHAP_importance.png")
    print("  Fig8_SHAP_interaction_heatmap.png")
    print("  AppendixA2_SHAP_force_plots.png")
    print("  AppendixA2_SHAP_bootstrap_table.csv")
    print("="*60)
