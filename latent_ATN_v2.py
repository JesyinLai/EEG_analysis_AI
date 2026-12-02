##Description: A script to pull together critical endpoints and evaluate a latent space variable that models neurodegeneration from them.
##This script can run either:
##  1) a 2-variable latent model
##  2) a hierarchical latent model
##  3) a composite cognition model
##
##It fits the SEM on training data and validates on a separate validation dataset.

##### INITIALIZATION #####
import pandas as pd
import numpy as np
from semopy import Model, calc_stats
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import f_oneway
from sklearn.decomposition import FactorAnalysis

##Initial Variables
train_file = r'petSUVR_patients_select_df_hitlab_lmu_train_test.csv'
val_file = r'petSUVR_val_df_hitlab_lmu_true_cerad_suvr_22.csv'

use_other_decomp=True # uses factor analysis
model_type = 'two_variable'   # options: 'two_variable', 'hierarchical', 'composite_cog'
k_var = 1.0
scale_var = 0   # 0 for raw eta, 1 for sigmoid-scaled eta
load=1 # set loadings for two_variable, 0 is free loadings

if model_type == 'two_variable':
    raw_cols = ['COMP_CBL', 'cerad_total_score']
elif model_type == 'hierarchical':
    raw_cols = ['COMP_CBL', 'cerad_total_score', 'MMSE']
elif model_type == 'composite_cog':
    raw_cols = ['COMP_CBL', 'cerad_total_score', 'MMSE']
else:
    raise ValueError(f"Invalid model_type: {model_type}")

ref_values = {
    'COMP_CBL': {'mean': 1.05, 'std': 0.16},
    'ptau_CSF': {'mean': 62, 'std': 26},
    'cerad_total_score': {'mean': 79.7, 'std': 9.0},
    'MMSE': {'mean': 28.98, 'std': 1.2}
}

##### FUNCTIONS #####
def robust_sigmoid_scaling(data, k=1.0):
    p5 = np.percentile(data, 5)
    p95 = np.percentile(data, 95)
    median = np.median(data)

    ipr = p95 - p5
    if ipr == 0:
        return np.full_like(data, 0.5)

    scaling_factor = 6.0 / ipr
    z = k * scaling_factor * (data - median)
    return 1 / (1 + np.exp(-z))


def get_model_spec(model_type):
    if model_type == 'two_variable':
        if load ==0:
            desc = """
            eta =~ COMP_CBL + cerad_total_score
            eta ~~ 1*eta
            """
        else:
            desc = """
            eta =~ 1*COMP_CBL + 1*cerad_total_score
            eta ~~ 1*eta
            """
        model_cols = ['COMP_CBL', 'cerad_total_score']
        indicator_parent = {
            'COMP_CBL': 'eta',
            'cerad_total_score': 'eta'
        }

    elif model_type == 'hierarchical':
        desc = """
        amyloid =~ 1*COMP_CBL
        cog =~ cerad_total_score + MMSE
        eta =~ amyloid + cog

        cerad_total_score ~~ MMSE

        amyloid ~~ 1*amyloid
        cog ~~ 1*cog
        eta ~~ 1*eta
        """
        model_cols = ['COMP_CBL', 'cerad_total_score', 'MMSE']
        indicator_parent = {
            'COMP_CBL': 'amyloid',
            'cerad_total_score': 'cog',
            'MMSE': 'cog'
        }

    elif model_type == 'composite_cog':
        desc = """
        eta =~ 1*COMP_CBL + 1*cog_composite
        eta ~~ 1*eta
        """
        model_cols = ['COMP_CBL', 'cog_composite']
        indicator_parent = {
            'COMP_CBL': 'eta',
            'cog_composite': 'eta'
        }
    else:
        raise ValueError(f"Invalid model_type: {model_type}")

    return desc, model_cols, indicator_parent


def preprocess_dataset(df_raw, raw_cols, ref_values, model_type):
    data = df_raw[raw_cols].copy()
    diag = df_raw['diag'].tolist() if 'diag' in df_raw.columns else ['Unknown'] * len(df_raw)

    data_scaled = pd.DataFrame(index=data.index)

    ## Standardize using healthy reference values
    for col in raw_cols:
        data_scaled[col] = (data[col] - ref_values[col]['mean']) / ref_values[col]['std']

    ## Reverse-code cognition so higher = more disease
    if 'cerad_total_score' in data_scaled.columns:
        data_scaled['cerad_total_score'] = data_scaled['cerad_total_score'] * -1
    if 'MMSE' in data_scaled.columns:
        data_scaled['MMSE'] = data_scaled['MMSE'] * -1

    ## Create cognition composite if requested
    if model_type == 'composite_cog':
        data_scaled['cog_composite'] = data_scaled[['cerad_total_score', 'MMSE']].mean(axis=1)

    return data, data_scaled, diag


def extract_loadings(model, inspect_df, model_cols, model_type):
    obs_loading_df = inspect_df[
        (inspect_df['op'] == '~') &
        (inspect_df['lval'].isin(model_cols))
    ].copy()

    obs_loadings = dict(zip(obs_loading_df['lval'], obs_loading_df['Estimate']))
    obs_loading_latent = dict(zip(obs_loading_df['lval'], obs_loading_df['rval']))

    second_order_loadings = None
    if model_type == 'hierarchical':
        second_order_df = inspect_df[
            (inspect_df['op'] == '~') &
            (inspect_df['lval'].isin(['amyloid', 'cog'])) &
            (inspect_df['rval'] == 'eta')
        ].copy()
        second_order_loadings = dict(zip(second_order_df['lval'], second_order_df['Estimate']))

    return obs_loadings, obs_loading_latent, second_order_loadings


def evaluate_dataset(
    dataset_name,
    model,
    data,
    data_scaled,
    diag,
    model_cols,
    indicator_parent,
    obs_loadings,
    obs_loading_latent,
    ref_values,
    model_type,
    k_var,
    scale_var
):
    print(f"\n{'='*20} {dataset_name.upper()} RESULTS {'='*20}")

    ## Predict latent scores
    if use_other_decomp:
        fa_sign = 1 if np.sum(model.components_[0]) >= 0 else -1
        raw_scores = model.transform(data_scaled[model_cols].values)[:, 0]
        factor_scores = pd.DataFrame({'eta': fa_sign * raw_scores}, index=data_scaled.index)
    else:
        factor_scores = model.predict_factors(data_scaled[model_cols])

    for latent_name in factor_scores.columns:
        data_scaled[latent_name] = factor_scores[latent_name]

    if 'eta' not in data_scaled.columns:
        raise ValueError(f"No eta scores were returned for {dataset_name} dataset.")

    ## Correlation matrix
    corr_vars = [c for c in model_cols if c in data_scaled.columns] + [c for c in factor_scores.columns]
    corr_matrix = data_scaled[corr_vars].corr()
    print("\nCorrelation Matrix (Standardized):\n", corr_matrix)

    ## Variance explained by eta
    print("\nVariance Explained by eta (R^2):")
    for col in model_cols:
        valid_idx = data_scaled[[col, 'eta']].dropna().index
        corr = np.corrcoef(
            data_scaled.loc[valid_idx, col],
            data_scaled.loc[valid_idx, 'eta']
        )[0, 1]
        print(f"{col}: {corr**2:.3f}")

    ## Loadings
    if use_other_decomp:
        fa_sign = 1 if np.sum(model.components_[0]) >= 0 else -1
        print('\nFactor Loadings (FA):\n')
        for col, lval in zip(model_cols, fa_sign * model.components_[0]):
            print(f"  {col}: {lval:.4f}")
        print('\nCommunalities:\n')
        for col, comm in zip(model_cols, 1 - model.noise_variance_):
            print(f"  {col}: {comm:.4f}")
        mae_report = pd.Series(dtype=float)
    else:
        print('\nVariable Loadings:\n')
        for col in model_cols:
            print(f"{col}: {obs_loadings[col]} (via {obs_loading_latent[col]})")

        ## Residuals
        resid = 'resid_'
        for col in model_cols:
            parent_latent = indicator_parent[col]
            loading = obs_loadings[col]
            data_scaled[f'resid_{col}'] = data_scaled[col] - (loading * data_scaled[parent_latent])

        residual_cols = [f"{resid}{col}" for col in model_cols]
        res_corr = data_scaled[residual_cols].corr()
        print("\nResidual Correlation Matrix:")
        print(res_corr)

        ## Unscaled residuals where possible
        residuals_unscaled = pd.DataFrame(index=data_scaled.index)
        for col in model_cols:
            if col not in ref_values:
                continue

            resid_unscaled = data_scaled[f'resid_{col}'].copy()
            if col in ['cerad_total_score', 'MMSE']:
                resid_unscaled = resid_unscaled * -1

            residuals_unscaled[col] = (resid_unscaled * ref_values[col]['std']) + ref_values[col]['mean']

        if not residuals_unscaled.empty:
            print("\nResiduals in Original Units (where available):")
            print(residuals_unscaled.head())

        ## Predictions
        preds_scaled = pd.DataFrame(index=data_scaled.index)
        for col in model_cols:
            parent_latent = indicator_parent[col]
            preds_scaled[f'pred_{col}'] = data_scaled[parent_latent] * obs_loadings[col]

        preds_unscaled = pd.DataFrame(index=data_scaled.index)
        for col in model_cols:
            if col not in ref_values:
                continue

            pred = preds_scaled[f'pred_{col}'].copy()
            if col in ['cerad_total_score', 'MMSE']:
                pred = pred * -1

            preds_unscaled[col] = (pred * ref_values[col]['std']) + ref_values[col]['mean']

        ## Error report
        error_report = pd.DataFrame(index=data_scaled.index)
        for col in model_cols:
            if col in ref_values:
                original = data[col].values
                predicted = preds_unscaled[col].values
                error_report[f'{col}_abs_error'] = np.abs(original - predicted)

        if model_type == 'composite_cog':
            error_report['cog_composite_abs_error_std_units'] = np.abs(
                data_scaled['cog_composite'].values - preds_scaled['pred_cog_composite'].values
            )

        mae_report = error_report.mean()
        print("\nMean Absolute Error:")
        print(mae_report)

    ## Eta for plotting
    scaled_eta = robust_sigmoid_scaling(data_scaled['eta'], k=k_var)
    unscaled_eta = data_scaled['eta']

    if scale_var == 0:
        eta_plot = unscaled_eta
    elif scale_var == 1:
        eta_plot = scaled_eta
    else:
        print(f'\nInvalid argument of {scale_var} given. Using unscaled eta values for plotting.\n')
        eta_plot = unscaled_eta

    ## Scatterplot
    seen_labels = set()
    plt.figure(figsize=(10, 5))
    for i in range(len(eta_plot)):
        val = eta_plot.iloc[i]
        label = diag[i]
        plot_label = label if label not in seen_labels else "_"
        seen_labels.add(label)

        if label == 'AD':
            plt.plot(i, val, 'ro', label=plot_label)
        elif label == 'MCI':
            plt.plot(i, val, 'bo', label=plot_label)
        elif label == 'SCD':
            plt.plot(i, val, 'go', label=plot_label)
        else:
            plt.plot(i, val, 'ko', label=plot_label)

    plt.xlabel('Patient Index')
    plt.ylabel('Latent Variable (eta)')
    plt.title(f'{dataset_name}: Diagnostic Category vs. Eta Values ({model_type})')
    plt.legend()
    plt.tight_layout()
    plt.show()

    ## Boxplot
    plot_df = pd.DataFrame({'eta': eta_plot, 'Diagnosis': diag})
    diag_order = ['SCD', 'MCI', 'AD','NAD']
    default_colors = {'AD': 'red', 'MCI': 'blue', 'SCD': 'green','NAD':'purple'}
    unique_diags = plot_df['Diagnosis'].unique()
    color_palette = {d: default_colors.get(d, 'gray') for d in unique_diags}

    plt.figure(figsize=(10, 7))
    sns.boxplot(
        x='Diagnosis',
        y='eta',
        hue='Diagnosis',
        data=plot_df,
        order=diag_order,
        palette=color_palette,
        width=0.5,
        fliersize=0
    )
    sns.stripplot(
        x='Diagnosis',
        y='eta',
        data=plot_df,
        order=diag_order,
        color='black',
        alpha=0.4,
        jitter=True
    )

    plt.title(f'{dataset_name}: Latent Variable Distribution by Diagnosis ({model_type})', fontsize=14)
    plt.ylabel('Latent Variable', fontsize=12)
    plt.xlabel('Diagnostic Category', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

    return data_scaled, factor_scores, mae_report, plot_df


##### MAIN #####
np.random.seed(42)

desc, model_cols, indicator_parent = get_model_spec(model_type)

print(f"\nRunning model type: {model_type}")
print("\nModel specification:\n", desc)

## Load train and validation data
train_raw = pd.read_csv(train_file, header=0)
val_raw = pd.read_csv(val_file, header=0)

## Drop rows with missing values
train_raw = train_raw.dropna(subset=raw_cols)
val_raw = val_raw.dropna(subset=raw_cols)

## Preprocess both datasets the same way
train_data, train_scaled, train_diag = preprocess_dataset(train_raw, raw_cols, ref_values, model_type)
val_data, val_scaled, val_diag = preprocess_dataset(val_raw, raw_cols, ref_values, model_type)

print(f"Train N: {len(train_data)}")
print(f"Validation N: {len(val_data)}")

## Fit on training set only

if use_other_decomp:
    model = FactorAnalysis(n_components=1)
else:
    model = Model(desc)
    
model.fit(train_scaled[model_cols])

if not use_other_decomp:
    ## Model fit stats are only meaningful for training fit
    print("\n==================== TRAIN MODEL FIT ====================")
    inspect = model.inspect()
    print("\nParameter Table:\n", inspect)

    obs_loadings, obs_loading_latent, second_order_loadings = extract_loadings(
        model=model,
        inspect_df=inspect,
        model_cols=model_cols,
        model_type=model_type
    )

    print("\nObserved Variable Loadings:")
    for col in model_cols:
        print(f"{col}: loading={obs_loadings.get(col)}, latent={obs_loading_latent.get(col)}")

    if model_type == 'hierarchical' and second_order_loadings is not None:
        print("\nSecond-Order Loadings onto eta:")
        for latent_name in ['amyloid', 'cog']:
            print(f"{latent_name}: {second_order_loadings.get(latent_name)}")

    # stats = calc_stats(model)
    # print("\nModel Fit Statistics (Training Only):")
    # print(stats.T)

else:
    fa_sign = 1 if np.sum(model.components_[0]) >= 0 else -1
    obs_loadings = {col: float(fa_sign * model.components_[0][i]) for i, col in enumerate(model_cols)}
    obs_loading_latent = {col: 'eta' for col in model_cols}
    second_order_loadings = None

## Evaluate on training set
train_results, train_factor_scores, train_mae, train_plot = evaluate_dataset(
    dataset_name='train',
    model=model,
    data=train_data,
    data_scaled=train_scaled.copy(),
    diag=train_diag,
    model_cols=model_cols,
    indicator_parent=indicator_parent,
    obs_loadings=obs_loadings,
    obs_loading_latent=obs_loading_latent,
    ref_values=ref_values,
    model_type=model_type,
    k_var=k_var,
    scale_var=scale_var
)

## Evaluate on validation set
val_results, val_factor_scores, val_mae, val_plot = evaluate_dataset(
    dataset_name='validation',
    model=model,
    data=val_data,
    data_scaled=val_scaled.copy(),
    diag=val_diag,
    model_cols=model_cols,
    indicator_parent=indicator_parent,
    obs_loadings=obs_loadings,
    obs_loading_latent=obs_loading_latent,
    ref_values=ref_values,
    model_type=model_type,
    k_var=k_var,
    scale_var=scale_var
)

print("\n==================== SUMMARY ====================")
print("\nTraining MAE:")
print(train_mae)

groups = [train_plot[train_plot['Diagnosis']==d]['eta'] for d in ['SCD','MCI','AD']]
print(f_oneway(*groups))

# means = train_plot.groupby('Diagnosis')['eta'].mean()
# stds = train_plot.groupby('Diagnosis')['eta'].std()
# print("\nTraining means:")
# print(means)
# print("\nTraining std:")
# print(stds)

print("\nValidation MAE:")
print(val_mae)

groups = [val_plot[val_plot['Diagnosis']==d]['eta'] for d in ['SCD','MCI','AD']]
print(f_oneway(*groups))

# means = val_plot.groupby('Diagnosis')['eta'].mean()
# stds = val_plot.groupby('Diagnosis')['eta'].std()
# print("\nValidation means:")
# print(means)
# print("\nValidation std:")
# print(stds)

if not use_other_decomp:
    stats = calc_stats(model)
    print("\nModel Fit Statistics (Training Only):")
    print(stats.T)

#### save results in csv ####
# Train export: use eta + model-included values from train_results
train_export = pd.DataFrame({
    'eta': train_results['eta'].values,
    'sub_id': train_raw.loc[train_results.index, 'sub_id'].values,
    'EEG_datapath': train_raw.loc[train_results.index, 'EEG_datapath'].values,
    'suvr': train_results['COMP_CBL'].values,
    'cerad': train_results['cerad_total_score'].values
})


# Validation export: use eta + model-included values from val_results
val_export = pd.DataFrame({
    'eta': val_results['eta'].values,
    'sub_id': val_raw.loc[val_results.index, 'sub_id'].values,
    'EEG_datapath': val_raw.loc[val_results.index, 'EEG_datapath'].values,
    'suvr': val_results['COMP_CBL'].values,
    'cerad': val_results['cerad_total_score'].values
})


if load==0:
  
    train_csv='dev_eta_two_variable_free.csv'
    train_export.to_csv(train_csv, index=False)
    val_csv='validation_eta_two_variable_free.csv'
    val_export.to_csv(val_csv, index=False)
    
else:
    train_csv='dev_eta_two_variable.csv'
    train_export.to_csv(train_csv, index=False)
    val_csv='validation_eta_two_variable.csv'
    val_export.to_csv(val_csv, index=False)
