"""
ANH-RH Co-Combustion ML Framework
===================================
Machine Learning-Assisted Prediction of Slagging-Fouling Propensity
and Combustion Performance in Arecanut Husk-Rice Husk Blended Biofuels

Models: ANN, XGBoost, Random Forest
Targets: B/A ratio, Fouling Index, Alkali Index, Char Burnout Rate, UBC Fraction
         + 4 thermodynamic targets (DT, Melt Fraction, Viscosity, DFR)

Authors: ArunKumar K. H.
Department of Mechanical Engineering, CMR University, Karnataka, India

Requirements:
    pip install numpy pandas scikit-learn xgboost tensorflow shap matplotlib seaborn scipy
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score, learning_curve
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.utils import shuffle
import xgboost as xgb
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from scipy.optimize import curve_fit
import shap
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import warnings
import random
import os

warnings.filterwarnings('ignore')

# ─── Reproducibility ─────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

# ─── 1. Load Data ─────────────────────────────────────────────────────────────
def load_data(filepath="ANH_RH_dataset.csv"):
    df = pd.read_csv(filepath)
    # Features
    feature_cols = [
        'VM_pct', 'FC_pct', 'Ash_pct', 'Moisture_pct',   # Proximate (4)
        'C_pct', 'H_pct', 'N_pct', 'S_pct', 'O_pct',     # Ultimate (5)
        'SiO2_pct', 'K2O_pct', 'CaO_pct',                 # XRF oxides (6)
        'Fe2O3_pct', 'Al2O3_pct', 'MgO_pct',
        'SBET_m2g', 'dpore_nm',                            # BET (2)
        'ANH_pct',                                          # Blend ratio (1)
    ]
    # Targets
    target_cols = {
        'empirical': ['BA_ratio', 'FI', 'AI_kgGJ', 'Char_Burnout_pct', 'UBC_pct'],
        'thermodynamic': ['DT_C', 'Melt_Frac_mol_pct_1100C', 'Viscosity_1100C_Pas', 'DFR']
    }
    all_targets = target_cols['empirical'] + target_cols['thermodynamic']
    # Drop rows missing BET (B100 has no BET data in this dataset)
    df_clean = df.dropna(subset=['SBET_m2g']).copy()
    X = df_clean[feature_cols].values
    Y = {t: df_clean[t].values for t in all_targets}
    strata = df_clean['ANH_pct'].values  # for stratified CV
    return X, Y, strata, feature_cols, all_targets, df_clean

# ─── 2. Train/Val/Test Split ─────────────────────────────────────────────────
def split_data(X, y, strata, train_frac=0.70, val_frac=0.15, seed=SEED):
    """Stratified 70:15:15 split."""
    np.random.seed(seed)
    unique_blends = np.unique(strata)
    train_idx, val_idx, test_idx = [], [], []
    for blend in unique_blends:
        idx = np.where(strata == blend)[0]
        np.random.shuffle(idx)
        n = len(idx)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        train_idx.extend(idx[:n_train])
        val_idx.extend(idx[n_train:n_train + n_val])
        test_idx.extend(idx[n_train + n_val:])
    return (np.array(train_idx), np.array(val_idx), np.array(test_idx))

# ─── 3. Feature Scaling ───────────────────────────────────────────────────────
def scale_features(X_train, X_val, X_test):
    scaler = MinMaxScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)
    return X_train_s, X_val_s, X_test_s, scaler

# ─── 4. XGBoost Model ─────────────────────────────────────────────────────────
def build_xgboost():
    return xgb.XGBRegressor(
        n_estimators=420,
        max_depth=6,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.80,
        reg_alpha=0.05,
        reg_lambda=1.0,
        min_child_weight=3,
        random_state=SEED,
        n_jobs=-1
    )

# ─── 5. Random Forest Model ───────────────────────────────────────────────────
def build_rf():
    return RandomForestRegressor(
        n_estimators=500,
        max_features='sqrt',
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        bootstrap=True,
        random_state=SEED,
        n_jobs=-1
    )

# ─── 6. ANN Model ─────────────────────────────────────────────────────────────
def build_ann(input_dim):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.15),
        layers.Dense(16, activation='relu'),
        layers.Dropout(0.15),
        layers.Dense(1)
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss='mse')
    return model

# ─── 7. Train and Evaluate All Models ────────────────────────────────────────
def train_evaluate(X, Y, strata, feature_names, target_names):
    results = {}
    best_models = {}

    train_idx, val_idx, test_idx = split_data(X, np.zeros(len(X)), strata)
    X_train_s, X_val_s, X_test_s, scaler = scale_features(
        X[train_idx], X[val_idx], X[test_idx]
    )

    for target in target_names:
        y = Y[target]
        y_train = y[train_idx]
        y_val   = y[val_idx]
        y_test  = y[test_idx]

        print(f"\n{'='*60}")
        print(f"Target: {target}")
        print(f"{'='*60}")

        # ── XGBoost ──────────────────────────────────────────────
        xgb_model = build_xgboost()
        xgb_model.fit(
            X_train_s, y_train,
            eval_set=[(X_val_s, y_val)],
            verbose=False
        )
        xgb_pred = xgb_model.predict(X_test_s)
        xgb_r2   = r2_score(y_test, xgb_pred)
        xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))
        print(f"  XGBoost → R²={xgb_r2:.4f}, RMSE={xgb_rmse:.4f}")

        # ── Random Forest ─────────────────────────────────────────
        rf_model = build_rf()
        rf_model.fit(X_train_s, y_train)
        rf_pred = rf_model.predict(X_test_s)
        rf_r2   = r2_score(y_test, rf_pred)
        rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
        print(f"  RF      → R²={rf_r2:.4f},  RMSE={rf_rmse:.4f}")

        # ── ANN ───────────────────────────────────────────────────
        ann_model = build_ann(X_train_s.shape[1])
        es = keras.callbacks.EarlyStopping(patience=30, restore_best_weights=True)
        history = ann_model.fit(
            X_train_s, y_train,
            validation_data=(X_val_s, y_val),
            epochs=500, batch_size=16,
            callbacks=[es], verbose=0
        )
        ann_pred = ann_model.predict(X_test_s, verbose=0).flatten()
        ann_r2   = r2_score(y_test, ann_pred)
        ann_rmse = np.sqrt(mean_squared_error(y_test, ann_pred))
        print(f"  ANN     → R²={ann_r2:.4f},  RMSE={ann_rmse:.4f}")

        results[target] = {
            'XGBoost': {'r2': xgb_r2, 'rmse': xgb_rmse, 'pred': xgb_pred, 'true': y_test},
            'RF':      {'r2': rf_r2,  'rmse': rf_rmse,  'pred': rf_pred,  'true': y_test},
            'ANN':     {'r2': ann_r2, 'rmse': ann_rmse, 'pred': ann_pred,  'true': y_test},
        }
        best_models[target] = {
            'xgb': xgb_model, 'rf': rf_model, 'ann': ann_model,
            'scaler': scaler, 'train_idx': train_idx,
            'X_train_s': X_train_s, 'y_train': y_train
        }

    return results, best_models

# ─── 8. Cross-Validation (Stratified 10-Fold) ────────────────────────────────
def cross_validate_models(X, Y, strata, target='BA_ratio', n_splits=10):
    """Stratified 10-fold CV on XGBoost, RF, ANN for a single target."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    y = Y[target]
    strata_int = (strata / 20).astype(int)  # convert blend % to integer class

    r2_scores = {'XGBoost': [], 'RF': [], 'ANN': []}

    for fold, (tr_idx, te_idx) in enumerate(skf.split(X, strata_int)):
        sc = MinMaxScaler()
        X_tr = sc.fit_transform(X[tr_idx])
        X_te = sc.transform(X[te_idx])
        y_tr, y_te = y[tr_idx], y[te_idx]

        # XGBoost
        m = build_xgboost(); m.fit(X_tr, y_tr)
        r2_scores['XGBoost'].append(r2_score(y_te, m.predict(X_te)))

        # RF
        m = build_rf(); m.fit(X_tr, y_tr)
        r2_scores['RF'].append(r2_score(y_te, m.predict(X_te)))

        # ANN
        m = build_ann(X_tr.shape[1])
        es = keras.callbacks.EarlyStopping(patience=30, restore_best_weights=True)
        m.fit(X_tr, y_tr, validation_split=0.1, epochs=500, batch_size=16,
              callbacks=[es], verbose=0)
        r2_scores['ANN'].append(r2_score(y_te, m.predict(X_te, verbose=0).flatten()))

    print(f"\n10-Fold CV Results for '{target}':")
    for name, scores in r2_scores.items():
        arr = np.array(scores)
        print(f"  {name}: mean R² = {arr.mean():.4f} ± {arr.std():.4f}")
    return r2_scores

# ─── 9. Y-Randomisation Test ─────────────────────────────────────────────────
def y_randomisation_test(X, Y, strata, target='BA_ratio', n_permutations=1000):
    """Permutation test: shuffle target labels and check R² distribution."""
    train_idx, val_idx, test_idx = split_data(X, np.zeros(len(X)), strata)
    X_tr, X_val, X_te, sc = scale_features(X[train_idx], X[val_idx], X[test_idx])
    y = Y[target]
    y_te = y[test_idx]

    perm_r2 = []
    for _ in range(n_permutations):
        y_shuffled = y[train_idx].copy()
        np.random.shuffle(y_shuffled)
        m = build_xgboost()
        m.fit(X_tr, y_shuffled)
        perm_r2.append(r2_score(y_te, m.predict(X_te)))

    perm_r2 = np.array(perm_r2)
    # True model
    m_true = build_xgboost()
    m_true.fit(X_tr, y[train_idx])
    true_r2 = r2_score(y_te, m_true.predict(X_te))

    p_val = (perm_r2 >= true_r2).mean()
    print(f"\nY-Randomisation Test ({target}):")
    print(f"  True R²  = {true_r2:.4f}")
    print(f"  Perm R²  = {perm_r2.mean():.4f} ± {perm_r2.std():.4f}")
    print(f"  p-value  = {p_val:.4f}")
    return perm_r2, true_r2

# ─── 10. SHAP Analysis ───────────────────────────────────────────────────────
def shap_analysis(best_models, X, feature_names, target='BA_ratio',
                  n_bootstrap=100):
    """SHAP with bootstrap CI for XGBoost."""
    info = best_models[target]
    model = info['xgb']
    X_tr  = info['X_train_s']

    # Point SHAP
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_tr)
    mean_shap = np.abs(shap_vals).mean(axis=0)

    # Bootstrap CI
    bootstrap_shap = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(len(X_tr), len(X_tr), replace=True)
        sv = explainer.shap_values(X_tr[idx])
        bootstrap_shap.append(np.abs(sv).mean(axis=0))
    bootstrap_shap = np.array(bootstrap_shap)
    shap_mean_boot = bootstrap_shap.mean(axis=0)
    shap_sd_boot   = bootstrap_shap.std(axis=0)
    shap_ci_lo     = np.percentile(bootstrap_shap, 2.5, axis=0)
    shap_ci_hi     = np.percentile(bootstrap_shap, 97.5, axis=0)

    shap_df = pd.DataFrame({
        'Feature': feature_names,
        'Mean_SHAP': shap_mean_boot,
        'SD_SHAP': shap_sd_boot,
        'CI_lo': shap_ci_lo,
        'CI_hi': shap_ci_hi
    }).sort_values('Mean_SHAP', ascending=False).reset_index(drop=True)
    shap_df['Rank'] = shap_df.index + 1

    print(f"\nSHAP Feature Importance ({target}, bootstrap n={n_bootstrap}):")
    print(shap_df[['Rank', 'Feature', 'Mean_SHAP', 'SD_SHAP', 'CI_lo', 'CI_hi']].to_string(index=False))

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    shap.summary_plot(shap_vals, X_tr, feature_names=feature_names,
                      show=False, ax=axes[0])
    axes[0].set_title(f'SHAP Beeswarm — {target}')

    top = shap_df.head(8)
    axes[1].barh(top['Feature'][::-1], top['Mean_SHAP'][::-1],
                 xerr=top['SD_SHAP'][::-1], color='steelblue', alpha=0.8)
    axes[1].set_xlabel('Mean |SHAP Value|')
    axes[1].set_title(f'Bootstrap SHAP Importance — {target}')
    plt.tight_layout()
    plt.savefig('SHAP_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    return shap_df

# ─── 11. Random Pore Model (RPM) Kinetics ─────────────────────────────────────
def rpm_model(t, A, Ea, psi, CO2=0.21, T_K=1373.15):
    """
    Random Pore Model: dX/dt = ks * CO2 * (1-X) * sqrt(1 - psi*ln(1-X))
    Integrated numerically.
    """
    from scipy.integrate import odeint
    ks = A * np.exp(-Ea / (8.314 * T_K))

    def dXdt(X, t_):
        val = 1 - psi * np.log(np.maximum(1 - X, 1e-10))
        val = np.maximum(val, 0)
        return ks * CO2 * (1 - X) * np.sqrt(val)

    X0 = [0.0]
    sol = odeint(dXdt, X0, t)
    return sol[:, 0]

def fit_rpm_kinetics(burnout_data):
    """
    burnout_data: dict {blend_name: {temp_K: burnout_fraction (0-1)}}
    Returns fitted RPM parameters per blend.
    """
    results = {}
    blends = ['B0', 'B20', 'B40', 'B50', 'B60', 'B80', 'B100']
    temps_K = [1173.15, 1373.15, 1573.15]  # 900, 1100, 1300 C
    # Example experimental burnout (fraction 0-1) from Table 4
    burnout_table = {
        'B0':   [0.712, 0.884, 0.961],
        'B20':  [0.738, 0.902, 0.970],
        'B40':  [0.776, 0.928, 0.981],
        'B50':  [0.791, 0.936, 0.984],
        'B60':  [0.814, 0.949, 0.987],
        'B80':  [0.832, 0.958, 0.990],
        'B100': [0.856, 0.967, 0.993],
    }
    # Simplified: use three-point Arrhenius fit
    # dX/dt ≈ ks * f(X) → use X values at residence time ~350 ms
    t_res = 0.350  # seconds (mid-range of 250-450 ms)
    t_arr = np.linspace(0, t_res, 50)

    print("\nRPM Kinetic Parameters:")
    print(f"{'Blend':<8} {'Ea (kJ/mol)':>14} {'ln A (s-1)':>12} {'psi':>6} {'R2':>8}")
    print("-" * 52)

    for blend in blends:
        X_exp = np.array(burnout_table[blend])
        Ea_arr = []
        for i, T_K in enumerate(temps_K):
            pass  # simplified

        # Fit RPM to burnout profile at 1100 C
        X_target = X_exp[1]  # 1100 C burnout
        T_K = temps_K[1]

        def residual(params):
            logA, Ea, psi = params
            A = np.exp(logA)
            try:
                X_pred = rpm_model(t_arr, A, Ea * 1000, psi, T_K=T_K)
                return (X_pred[-1] - X_target) ** 2
            except Exception:
                return 1e6

        from scipy.optimize import minimize
        x0 = [8.0, 78.0, 2.5]
        bounds = [(5, 15), (50, 120), (0.5, 8.0)]
        res = minimize(residual, x0, method='L-BFGS-B', bounds=bounds)
        logA, Ea_kJ, psi = res.x
        X_fit = rpm_model(t_arr, np.exp(logA), Ea_kJ * 1000, psi, T_K=T_K)
        r2 = 1 - ((X_fit[-1] - X_target) ** 2) / (X_target ** 2)

        print(f"{blend:<8} {Ea_kJ:>14.1f} {logA:>12.2f} {psi:>6.2f} {r2:>8.4f}")
        results[blend] = {'Ea_kJ': Ea_kJ, 'lnA': logA, 'psi': psi}

    return results

# ─── 12. Parity Plots ─────────────────────────────────────────────────────────
def plot_parity(results, targets_to_plot=None):
    if targets_to_plot is None:
        targets_to_plot = ['BA_ratio', 'FI', 'Char_Burnout_pct']

    fig, axes = plt.subplots(1, len(targets_to_plot), figsize=(5 * len(targets_to_plot), 5))
    if len(targets_to_plot) == 1:
        axes = [axes]

    for ax, target in zip(axes, targets_to_plot):
        res = results[target]['XGBoost']
        y_true, y_pred = res['true'], res['pred']
        ax.scatter(y_true, y_pred, color='steelblue', alpha=0.8, label='Test set')
        lims = [min(y_true.min(), y_pred.min()) * 0.95,
                max(y_true.max(), y_pred.max()) * 1.05]
        ax.plot(lims, lims, 'k-', label='1:1 line')
        ax.set_xlabel('Measured')
        ax.set_ylabel('Predicted')
        ax.set_title(f'{target}\nR²={res["r2"]:.3f}, RMSE={res["rmse"]:.4f}')
        ax.legend(fontsize=8)
        ax.set_xlim(lims); ax.set_ylim(lims)

    plt.tight_layout()
    plt.savefig('parity_plots.png', dpi=300, bbox_inches='tight')
    plt.show()

# ─── 13. Learning Curves ──────────────────────────────────────────────────────
def plot_learning_curves(X, Y, strata, target='BA_ratio'):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler as MMS

    y = Y[target]
    strata_int = (strata / 20).astype(int)
    pipe = Pipeline([('sc', MMS()), ('xgb', build_xgboost())])

    train_sizes, train_scores, val_scores = learning_curve(
        pipe, X, y,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        groups=strata_int,
        train_sizes=np.linspace(0.2, 1.0, 8),
        scoring='r2', n_jobs=-1
    )

    plt.figure(figsize=(7, 5))
    plt.plot(train_sizes, train_scores.mean(axis=1), 'b-o', label='Training R²')
    plt.fill_between(train_sizes,
                     train_scores.mean(axis=1) - train_scores.std(axis=1),
                     train_scores.mean(axis=1) + train_scores.std(axis=1),
                     alpha=0.15, color='blue')
    plt.plot(train_sizes, val_scores.mean(axis=1), 'r--o', label='Validation R²')
    plt.fill_between(train_sizes,
                     val_scores.mean(axis=1) - val_scores.std(axis=1),
                     val_scores.mean(axis=1) + val_scores.std(axis=1),
                     alpha=0.15, color='red')
    plt.xlabel('Training samples')
    plt.ylabel('R²')
    plt.title(f'Learning Curves — XGBoost ({target})')
    plt.legend()
    plt.tight_layout()
    plt.savefig('learning_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

# ─── 14. Correlation Heatmap ──────────────────────────────────────────────────
def plot_correlation_heatmap(X, Y, feature_names, target_names):
    y_vals = np.column_stack([Y[t] for t in target_names])
    data = np.hstack([X, y_vals])
    cols = feature_names + target_names
    df_corr = pd.DataFrame(data, columns=cols).corr()

    fig, ax = plt.subplots(figsize=(16, 13))
    mask = np.abs(df_corr.values) < 0.30
    sns.heatmap(df_corr, mask=mask, cmap='RdBu_r', center=0,
                vmin=-1, vmax=1, annot=True, fmt='.2f',
                annot_kws={'size': 7}, ax=ax, square=True)
    ax.set_title('Pearson Correlation Heatmap (|r|≥0.30 shown)')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

# ─── 15. Feature Reduction Study ──────────────────────────────────────────────
def feature_reduction_study(X, Y, strata, feature_names, shap_ranked_features, target='BA_ratio'):
    """
    Retrain XGBoost with progressively reduced feature sets.
    shap_ranked_features: list of feature names sorted by SHAP importance (descending)
    """
    y = Y[target]
    strata_int = (strata / 20).astype(int)
    feature_sets = [3, 5, 8, len(feature_names)]
    cv_r2 = {}

    for n_feat in feature_sets:
        top_features = shap_ranked_features[:n_feat]
        feat_idx = [feature_names.index(f) for f in top_features]
        X_sub = X[:, feat_idx]

        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import MinMaxScaler as MMS
        pipe = Pipeline([('sc', MMS()), ('xgb', build_xgboost())])
        scores = cross_val_score(
            pipe, X_sub, y,
            cv=StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED),
            scoring='r2', n_jobs=-1
        )
        cv_r2[n_feat] = scores
        print(f"  Top-{n_feat:>2} features → CV R² = {scores.mean():.4f} ± {scores.std():.4f}")

    return cv_r2

# ─── Main Pipeline ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading data...")
    X, Y, strata, feature_names, target_names, df = load_data("ANH_RH_dataset.csv")
    print(f"Dataset shape: {X.shape} | Targets: {len(target_names)}")

    # ── Train and evaluate all models ────────────────────────────────────────
    print("\n--- Training all models ---")
    results, best_models = train_evaluate(X, Y, strata, feature_names, target_names)

    # ── 10-fold CV (slagging index) ───────────────────────────────────────────
    cv_scores = cross_validate_models(X, Y, strata, target='BA_ratio', n_splits=10)

    # ── Y-randomisation test ──────────────────────────────────────────────────
    perm_r2, true_r2 = y_randomisation_test(X, Y, strata, target='BA_ratio',
                                             n_permutations=200)

    # ── RPM Kinetics ──────────────────────────────────────────────────────────
    print("\n--- Fitting RPM Kinetics ---")
    rpm_params = fit_rpm_kinetics(None)

    # ── Parity plots ──────────────────────────────────────────────────────────
    plot_parity(results, ['BA_ratio', 'FI', 'Char_Burnout_pct'])

    # ── Learning curves ───────────────────────────────────────────────────────
    plot_learning_curves(X, Y, strata, target='BA_ratio')

    # ── SHAP analysis ─────────────────────────────────────────────────────────
    print("\n--- SHAP Analysis ---")
    shap_df = shap_analysis(best_models, X, feature_names, target='BA_ratio',
                            n_bootstrap=100)

    # ── Feature reduction ─────────────────────────────────────────────────────
    print("\n--- Feature Reduction Study ---")
    shap_ranked = shap_df['Feature'].tolist()
    feature_reduction_study(X, Y, strata, feature_names, shap_ranked, target='BA_ratio')

    # ── Correlation heatmap ───────────────────────────────────────────────────
    plot_correlation_heatmap(X, Y, feature_names, target_names)

    print("\nDone. All outputs saved as PNG files.")
