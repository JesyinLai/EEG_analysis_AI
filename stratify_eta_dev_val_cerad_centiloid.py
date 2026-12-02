# -*- coding: utf-8 -*-
"""
Create a frozen development / blind-validation split for SEM eta prediction.

Workflow
--------
1. Load petSUVR_all.csv.
2. Keep subjects with numeric COMP_CBL and cerad_total_score.
3. Reference-standardize Centiloid and CERAD and orient both so higher = worse.
4. Estimate a fixed-loading SEM eta for SPLIT STRATIFICATION ONLY:
       eta =~ 1*centiloid + 1*cerad_total_score
       eta ~~ 1*eta
5. Divide eta into quartiles.
6. Generate many candidate 69/22 splits, stratified by eta quartile.
7. Score every candidate using development-vs-validation balance in:
       eta, Centiloid, CERAD severity
   using absolute standardized mean differences (SMDs).
8. Freeze the best-balanced split.
9. Save development, blind-validation, split manifest, and balance reports.

Important
---------
This script uses NO EEG features for split selection.

The blind-validation set must remain completely excluded from all subsequent
EEG feature selection, PCA tuning, model selection, and hyperparameter tuning.
Only after the EEG pipeline is finalized using repeated CV on the development
set should it be evaluated once on the frozen blind-validation set.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedShuffleSplit
from semopy import Model


# ============================================================
# SETTINGS
# ============================================================

INPUT_CSV = r"petSUVR_all.csv"
CLINICAL_SOURCE_CSVS = [
    r"petSUVR_patients_select_df_hitlab_lmu_train_test.csv",
    r"petSUVR_val_df_hitlab_lmu_true_cerad_suvr_22.csv",
]
MMSE_COL = "MMSE"
PTAU_COL = "ptau (CSF)"
CLINICAL_MATCH_COL = "sub_id"

TRACER_COL_CANDIDATES = [
    "tracer",
    "Tracer",
    "PET_tracer",
    "pet_tracer",
]

tracer_params = {
    "flutemetamol": (121.42, -121.16),
    "florbetapir": (175.56, -182.64), #(188.22, -189.16),
    "florbetaben": (153.4, -154.9),
}

CENTILOID_COL = "centiloid"

OUTPUT_DIR = Path(
    "eta_frozen_dev_blind_split_eta"
)
OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SUVR_COL = "COMP_CBL"
CERAD_COL = "cerad_total_score"

# Preferred subject identifier, with fallback handled below.
SUBJECT_ID_CANDIDATES = [
    "sub_id",
    "ActiGliA-ID",
]

# Keep the blind-validation cohort fixed at 22.
# Development N is derived after excluding subjects without usable
# Centiloid (e.g. FDG PET) and/or CERAD.
N_BLIND = 22
N_DEV = None

# Search many stratified candidate splits.
N_CANDIDATE_SPLITS = 10000
BASE_RANDOM_SEED = 20260908

# Fixed healthy-reference values for CERAD.
CERAD_REF_MEAN = 79.7
CERAD_REF_STD = 9.0


# ============================================================
# HELPERS
# ============================================================

def choose_subject_id_column(df):
    for col in SUBJECT_ID_CANDIDATES:
        if col in df.columns:
            return col

    raise KeyError(
        "Could not find a subject ID column. "
        f"Tried: {SUBJECT_ID_CANDIDATES}"
    )



def choose_tracer_column(df):
    for col in TRACER_COL_CANDIDATES:
        if col in df.columns:
            return col
    raise KeyError(
        "Could not find PET tracer column. "
        f"Tried: {TRACER_COL_CANDIDATES}"
    )


def add_clinical_values_from_source_csvs(
    df,
    source_csvs,
    match_col="sub_id",
    clinical_cols=(MMSE_COL, PTAU_COL),
):
    """
    Import available MMSE and CSF p-tau values by sub_id.
    Missing values remain NaN.
    """
    if match_col not in df.columns:
        raise KeyError(
            f"INPUT_CSV is missing required column: {match_col}"
        )

    out = df.copy()
    out_keys = out[match_col].astype("string").str.strip()

    for clinical_col in clinical_cols:
        parts = []

        for fn in source_csvs:
            s = pd.read_csv(fn)

            missing = [
                c for c in [match_col, clinical_col]
                if c not in s.columns
            ]
            if missing:
                raise KeyError(
                    f"{fn} is missing required column(s): {missing}"
                )

            x = s[[match_col, clinical_col]].copy()
            x[match_col] = x[match_col].astype("string").str.strip()
            x[clinical_col] = pd.to_numeric(
                x[clinical_col],
                errors="coerce",
            )
            x = x.dropna(subset=[match_col, clinical_col])
            x["_source"] = os.path.basename(fn)
            parts.append(x)

        long = pd.concat(parts, ignore_index=True)

        conflicts = (
            long.groupby(match_col)[clinical_col]
            .nunique(dropna=True)
        )
        bad = conflicts[conflicts > 1].index.tolist()

        if bad:
            detail = (
                long[long[match_col].isin(bad)]
                .sort_values([match_col, "_source"])
            )
            raise ValueError(
                f"Conflicting {clinical_col} values for "
                f"{len(bad)} subject(s): {bad[:20]}\n"
                + detail.to_string(index=False)
            )

        lookup = (
            long.drop_duplicates(subset=[match_col], keep="first")
            .set_index(match_col)[clinical_col]
        )

        out[clinical_col] = out_keys.map(lookup)

        print(
            f"Imported {clinical_col} for "
            f"{out[clinical_col].notna().sum()} / {len(out)} rows."
        )

    return out


def add_centiloid_from_suvr(df):
    """
    Convert COMP_CBL SUVR to Centiloid:
        Centiloid = slope * COMP_CBL + intercept
    """
    out = df.copy()
    tracer_col = choose_tracer_column(out)

    out[SUVR_COL] = pd.to_numeric(
        out[SUVR_COL],
        errors="coerce",
    )

    tracer_norm = (
        out[tracer_col]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    out[CENTILOID_COL] = np.nan

    for tracer, (slope, intercept) in tracer_params.items():
        mask = tracer_norm.eq(tracer)
        out.loc[mask, CENTILOID_COL] = (
            slope * out.loc[mask, SUVR_COL] + intercept
        )

    unsupported = (
        out[SUVR_COL].notna()
        & out[CENTILOID_COL].isna()
    )

    if unsupported.any():
        vals = sorted(
            tracer_norm.loc[unsupported]
            .dropna()
            .unique()
            .tolist()
        )
        print(
            "WARNING: Centiloid could not be calculated for "
            f"{unsupported.sum()} row(s). Tracer values: {vals}"
        )

    print(
        f"Centiloid available for "
        f"{out[CENTILOID_COL].notna().sum()} / {len(out)} rows."
    )

    return out, tracer_col


def clinical_validate_eta_and_plot(df, dataset_name):
    """
    Spearman association of eta with MMSE and CSF p-tau.
    Only subjects with the respective clinical measure are used.
    """
    from scipy.stats import spearmanr
    import matplotlib.pyplot as plt

    rows = []

    for clinical_col in [MMSE_COL, PTAU_COL]:
        if clinical_col not in df.columns:
            continue

        tmp = df[["eta_split", clinical_col]].copy()
        tmp[clinical_col] = pd.to_numeric(
            tmp[clinical_col],
            errors="coerce",
        )
        tmp = tmp.dropna(subset=["eta_split", clinical_col])

        if len(tmp) < 3:
            print(
                f"{dataset_name}: insufficient {clinical_col} data "
                f"(N={len(tmp)})."
            )
            continue

        rho, p_value = spearmanr(
            tmp["eta_split"],
            tmp[clinical_col],
        )

        rows.append(
            {
                "dataset": dataset_name,
                "clinical_measure": clinical_col,
                "n": len(tmp),
                "spearman_rho": rho,
                "p_value": p_value,
            }
        )

        print(
            f"{dataset_name}: eta vs {clinical_col}: "
            f"N={len(tmp)}, rho={rho:.4f}, p={p_value:.6g}"
        )

        plt.figure(figsize=(6, 5))
        plt.scatter(
            tmp["eta_split"],
            tmp[clinical_col],
            alpha=0.75,
        )
        plt.xlabel(
            "True SEM eta (higher = greater disease severity)"
        )
        plt.ylabel(clinical_col)
        plt.title(
            f"{dataset_name}: eta vs {clinical_col}\n"
            f"Spearman rho = {rho:.3f}, p = {p_value:.3g}, N = {len(tmp)}"
        )
        plt.grid(alpha=0.3)
        plt.tight_layout()

        safe_col = (
            clinical_col
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
        )

        plt.savefig(
            OUTPUT_DIR / f"{dataset_name}_eta_vs_{safe_col}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    return pd.DataFrame(rows)



def prepare_eta_inputs(df):
    """
    Use Centiloid + CERAD for split eta construction.

    Centiloid is standardized across the full eligible cohort for this
    split-construction analysis. CERAD uses the fixed healthy reference
    and is reverse-coded so higher = worse.
    """
    out = df.copy()

    out[CENTILOID_COL] = pd.to_numeric(
        out[CENTILOID_COL],
        errors="coerce",
    )
    out[CERAD_COL] = pd.to_numeric(
        out[CERAD_COL],
        errors="coerce",
    )

    out = out.dropna(
        subset=[CENTILOID_COL, CERAD_COL]
    ).copy()

    cl_mean = out[CENTILOID_COL].mean()
    cl_std = out[CENTILOID_COL].std(ddof=1)

    if not np.isfinite(cl_std) or np.isclose(cl_std, 0.0):
        raise ValueError(
            "Centiloid standard deviation is zero or invalid."
        )

    out["z_centiloid"] = (
        out[CENTILOID_COL] - cl_mean
    ) / cl_std

    out["z_cerad_severity"] = -(
        (out[CERAD_COL] - CERAD_REF_MEAN)
        / CERAD_REF_STD
    )

    print(
        f"Centiloid standardization for split eta: "
        f"mean={cl_mean:.4f}, SD={cl_std:.4f}"
    )

    return out



def estimate_sem_eta_for_stratification(df):
    """
    Estimate fixed-loading SEM eta using:
      - standardized Centiloid
      - standardized disease-oriented CERAD

    Higher eta = greater disease severity.
    """

    model_df = df[
        [
            "z_centiloid",
            "z_cerad_severity",
        ]
    ].copy()

    # Rename standardized variables to the names used
    # in the SEM specification.
    model_df = model_df.rename(
        columns={
            "z_centiloid": "centiloid",
            "z_cerad_severity": "cerad_total_score",
        }
    )

    desc = """
    eta =~ 1*centiloid + 1*cerad_total_score
    eta ~~ 1*eta
    """

    model = Model(desc)

    model.fit(
        model_df
    )

    factor_scores = model.predict_factors(
        model_df
    )

    eta = pd.to_numeric(
        factor_scores["eta"],
        errors="coerce",
    )

    # Both inputs are disease-oriented:
    # higher Centiloid = worse
    # higher CERAD severity = worse
    severity_reference = model_df[
        [
            "centiloid",
            "cerad_total_score",
        ]
    ].mean(axis=1)

    corr = pd.Series(eta).corr(
        pd.Series(severity_reference),
        method="spearman",
    )

    # Latent factor sign is arbitrary, so enforce
    # higher eta = greater disease severity.
    if np.isfinite(corr) and corr < 0:
        eta = -eta

    return np.asarray(
        eta,
        dtype=float,
    )


def standardized_mean_difference(
    x_dev,
    x_blind,
):
    """
    SMD = (mean_dev - mean_blind) / pooled SD.

    Values near 0 indicate good distributional balance.
    """
    x_dev = np.asarray(
        x_dev,
        dtype=float,
    )

    x_blind = np.asarray(
        x_blind,
        dtype=float,
    )

    x_dev = x_dev[
        np.isfinite(x_dev)
    ]

    x_blind = x_blind[
        np.isfinite(x_blind)
    ]

    if (
        len(x_dev) < 2
        or len(x_blind) < 2
    ):
        return np.nan

    var_dev = np.var(
        x_dev,
        ddof=1,
    )

    var_blind = np.var(
        x_blind,
        ddof=1,
    )

    pooled_sd = np.sqrt(
        (
            var_dev
            + var_blind
        )
        / 2.0
    )

    if np.isclose(
        pooled_sd,
        0.0,
    ):
        if np.isclose(
            np.mean(x_dev),
            np.mean(x_blind),
        ):
            return 0.0

        return np.inf

    return (
        np.mean(x_dev)
        - np.mean(x_blind)
    ) / pooled_sd


def summarize_split_balance(
    df,
    dev_idx,
    blind_idx,
):
    """
    Calculate SMD balance for eta, Centiloid, and disease-oriented CERAD.
    """
    variables = {
        "eta": "eta_split",
        "Centiloid": CENTILOID_COL,
        "CERAD_severity": "z_cerad_severity",
    }

    rows = []

    for label, col in variables.items():

        dev_values = (
            df.iloc[dev_idx][col]
            .to_numpy(dtype=float)
        )

        blind_values = (
            df.iloc[blind_idx][col]
            .to_numpy(dtype=float)
        )

        smd = standardized_mean_difference(
            dev_values,
            blind_values,
        )

        rows.append(
            {
                "variable": label,
                "column": col,
                "dev_mean":
                    np.nanmean(dev_values),
                "blind_mean":
                    np.nanmean(blind_values),
                "dev_sd":
                    np.nanstd(
                        dev_values,
                        ddof=1,
                    ),
                "blind_sd":
                    np.nanstd(
                        blind_values,
                        ddof=1,
                    ),
                "smd": smd,
                "abs_smd": abs(smd),
            }
        )

    balance_df = pd.DataFrame(
        rows
    )

    return balance_df


def quartile_count_difference(
    df,
    dev_idx,
    blind_idx,
):
    """
    Secondary check of eta-quartile proportions.
    """
    dev_counts = (
        df.iloc[dev_idx][
            "eta_quartile"
        ]
        .value_counts(
            normalize=True
        )
        .sort_index()
    )

    blind_counts = (
        df.iloc[blind_idx][
            "eta_quartile"
        ]
        .value_counts(
            normalize=True
        )
        .sort_index()
    )

    all_levels = sorted(
        set(dev_counts.index)
        | set(blind_counts.index)
    )

    max_diff = 0.0

    for level in all_levels:
        d = float(
            dev_counts.get(
                level,
                0.0,
            )
        )

        b = float(
            blind_counts.get(
                level,
                0.0,
            )
        )

        max_diff = max(
            max_diff,
            abs(d - b),
        )

    return max_diff


# ============================================================
# LOAD + PREPARE
# ============================================================

raw = pd.read_csv(
    INPUT_CSV
)

raw = add_clinical_values_from_source_csvs(
    raw,
    CLINICAL_SOURCE_CSVS,
    match_col=CLINICAL_MATCH_COL,
    clinical_cols=[MMSE_COL, PTAU_COL],
)

raw, tracer_col = add_centiloid_from_suvr(
    raw
)

subject_id_col = (
    choose_subject_id_column(
        raw
    )
)


# ============================================================
# EXCLUDE SUBJECTS BEFORE SEM / STRATIFICATION
# ============================================================

EXCLUDED_SUBJECT_IDS = [
    "120-018",
]

# Normalize IDs before matching.
subject_ids_norm = (
    raw[subject_id_col]
    .astype("string")
    .str.strip()
)

exclude_mask = (
    subject_ids_norm
    .isin(
        EXCLUDED_SUBJECT_IDS
    )
)

excluded_rows = (
    raw.loc[
        exclude_mask
    ]
    .copy()
)

print(
    "\nSubjects explicitly excluded before stratification:"
)

if excluded_rows.empty:

    print(
        "WARNING: none of the requested exclusion IDs "
        "were found."
    )

else:

    print(
        excluded_rows[
            [subject_id_col]
        ]
        .to_string(
            index=False
        )
    )

raw = (
    raw.loc[
        ~exclude_mask
    ]
    .copy()
    .reset_index(
        drop=True
    )
)

# Safety check.
remaining_ids = (
    raw[subject_id_col]
    .astype("string")
    .str.strip()
)

still_present = sorted(
    set(
        EXCLUDED_SUBJECT_IDS
    )
    &
    set(
        remaining_ids.dropna()
    )
)

if still_present:

    raise RuntimeError(
        "Excluded subject(s) are still present: "
        f"{still_present}"
    )

print(
    f"\nRows remaining after explicit exclusion: "
    f"{len(raw)}"
)


# ============================================================
# CENTILOID / CERAD ELIGIBILITY
# ============================================================

eligible = prepare_eta_inputs(
    raw
)

eligible = eligible.reset_index(
    drop=False
).rename(
    columns={
        "index": "original_row_index"
    }
)

print(
    "Total rows:",
    len(raw),
)

print(
    "Eligible numeric Centiloid + CERAD:",
    len(eligible),
)

# Subjects without a supported amyloid tracer (for example FDG) have
# Centiloid = NaN and were excluded by prepare_eta_inputs().
#
# Keep blind validation fixed at N_BLIND and use every remaining eligible
# subject for development.
N_DEV = len(eligible) - N_BLIND

if N_DEV < 1:
    raise ValueError(
        f"Only {len(eligible)} eligible subjects remain, which is not enough "
        f"for a blind-validation set of {N_BLIND}."
    )

print(
    f"After Centiloid/CERAD eligibility filtering: "
    f"development N = {N_DEV}, blind validation N = {N_BLIND}."
)


# ============================================================
# SEM ETA USED FOR STRATIFICATION
# ============================================================

eligible[
    "eta_split"
] = (
    estimate_sem_eta_for_stratification(
        eligible
    )
)

if eligible[
    "eta_split"
].isna().any():
    raise ValueError(
        "SEM eta contains missing values."
    )


# ============================================================
# ETA QUARTILES
# ============================================================

eligible[
    "eta_quartile"
] = pd.qcut(
    eligible[
        "eta_split"
    ],
    q=4,
    labels=[
        "Q1",
        "Q2",
        "Q3",
        "Q4",
    ],
    duplicates="drop",
)

if (
    eligible[
        "eta_quartile"
    ].nunique()
    != 4
):
    raise ValueError(
        "Could not form four eta quartiles."
    )


print(
    "\nEta quartile counts:"
)

print(
    eligible[
        "eta_quartile"
    ].value_counts(
        sort=False
    )
)


# ============================================================
# SEARCH 69/22 STRATIFIED SPLITS
# ============================================================

candidate_rows = []

best = None

for candidate_number in range(
    N_CANDIDATE_SPLITS
):

    seed = (
        BASE_RANDOM_SEED
        + candidate_number
    )

    splitter = (
        StratifiedShuffleSplit(
            n_splits=1,
            test_size=N_BLIND,
            random_state=seed,
        )
    )

    dev_idx, blind_idx = next(
        splitter.split(
            np.zeros(
                len(eligible)
            ),
            eligible[
                "eta_quartile"
            ],
        )
    )

    balance_df = (
        summarize_split_balance(
            eligible,
            dev_idx,
            blind_idx,
        )
    )

    abs_smds = (
        balance_df[
            "abs_smd"
        ].to_numpy(dtype=float)
    )

    max_abs_smd = float(
        np.nanmax(abs_smds)
    )

    mean_abs_smd = float(
        np.nanmean(abs_smds)
    )

    eta_abs_smd = float(
        balance_df.loc[
            balance_df[
                "variable"
            ] == "eta",
            "abs_smd",
        ].iloc[0]
    )

    centiloid_abs_smd = float(
        balance_df.loc[
            balance_df[
                "variable"
            ] == "Centiloid",
            "abs_smd",
        ].iloc[0]
    )

    cerad_abs_smd = float(
        balance_df.loc[
            balance_df[
                "variable"
            ] == "CERAD_severity",
            "abs_smd",
        ].iloc[0]
    )

    quartile_prop_max_diff = (
        quartile_count_difference(
            eligible,
            dev_idx,
            blind_idx,
        )
    )

    row = {
        "candidate_number":
            candidate_number,
        "seed":
            seed,
        "max_abs_smd":
            max_abs_smd,
        "mean_abs_smd":
            mean_abs_smd,
        "eta_abs_smd":
            eta_abs_smd,
        "centiloid_abs_smd":
            centiloid_abs_smd,
        "cerad_abs_smd":
            cerad_abs_smd,
        "eta_quartile_max_prop_diff":
            quartile_prop_max_diff,
    }

    candidate_rows.append(
        row
    )

    # Primary criterion:
    # minimize the worst imbalance.
    #
    # Secondary:
    # minimize overall mean imbalance.
    #
    # Tertiary:
    # minimize eta imbalance, then quartile proportion difference.
    score_tuple = (
        max_abs_smd,
        mean_abs_smd,
        eta_abs_smd,
        quartile_prop_max_diff,
        seed,
    )

    if (
        best is None
        or score_tuple
        < best["score_tuple"]
    ):

        best = {
            "score_tuple":
                score_tuple,
            "seed":
                seed,
            "dev_idx":
                np.asarray(
                    dev_idx,
                    dtype=int,
                ),
            "blind_idx":
                np.asarray(
                    blind_idx,
                    dtype=int,
                ),
            "balance_df":
                balance_df.copy(),
        }


candidate_df = pd.DataFrame(
    candidate_rows
)

candidate_df = (
    candidate_df.sort_values(
        by=[
            "max_abs_smd",
            "mean_abs_smd",
            "eta_abs_smd",
            "eta_quartile_max_prop_diff",
            "seed",
        ],
        ascending=True,
    )
    .reset_index(drop=True)
)

candidate_df[
    "candidate_rank"
] = (
    np.arange(
        1,
        len(candidate_df) + 1,
    )
)


# ============================================================
# FREEZE BEST SPLIT
# ============================================================

dev_idx = best[
    "dev_idx"
]

blind_idx = best[
    "blind_idx"
]

dev_df = (
    eligible.iloc[
        dev_idx
    ]
    .copy()
    .reset_index(drop=True)
)

blind_df = (
    eligible.iloc[
        blind_idx
    ]
    .copy()
    .reset_index(drop=True)
)

dev_df[
    "sample_set"
] = "development"

blind_df[
    "sample_set"
] = "blind_validation"

frozen_all = pd.concat(
    [
        dev_df,
        blind_df,
    ],
    axis=0,
    ignore_index=True,
)


# ============================================================
# CLINICAL / BIOMARKER VALIDATION OF ETA
# ============================================================

dev_clinical_results = clinical_validate_eta_and_plot(
    dev_df,
    dataset_name="development",
)

blind_clinical_results = clinical_validate_eta_and_plot(
    blind_df,
    dataset_name="blind_validation",
)

clinical_results_all = pd.concat(
    [dev_clinical_results, blind_clinical_results],
    ignore_index=True,
)


# ============================================================
# FINAL REPORTS
# ============================================================

balance_df = (
    best[
        "balance_df"
    ].copy()
)

quartile_table = pd.crosstab(
    frozen_all[
        "eta_quartile"
    ],
    frozen_all[
        "sample_set"
    ],
)

summary = pd.DataFrame(
    [
        {
            "eligible_n":
                len(eligible),
            "development_n":
                len(dev_df),
            "blind_validation_n":
                len(blind_df),
            "selected_seed":
                best["seed"],
            "searched_candidate_splits":
                N_CANDIDATE_SPLITS,
            "max_abs_smd":
                balance_df[
                    "abs_smd"
                ].max(),
            "mean_abs_smd":
                balance_df[
                    "abs_smd"
                ].mean(),
            "eta_abs_smd":
                balance_df.loc[
                    balance_df[
                        "variable"
                    ] == "eta",
                    "abs_smd",
                ].iloc[0],
            "centiloid_abs_smd":
                balance_df.loc[
                    balance_df[
                        "variable"
                    ] == "Centiloid",
                    "abs_smd",
                ].iloc[0],
            "cerad_abs_smd":
                balance_df.loc[
                    balance_df[
                        "variable"
                    ] == "CERAD_severity",
                    "abs_smd",
                ].iloc[0],
        }
    ]
)


print(
    "\n======================================"
)

print(
    "SELECTED FROZEN SPLIT"
)

print(
    "======================================"
)

print(
    "Selected seed:",
    best["seed"],
)

print(
    "Development N:",
    len(dev_df),
)

print(
    "Blind validation N:",
    len(blind_df),
)

print(
    "\nBalance:"
)

print(
    balance_df[
        [
            "variable",
            "dev_mean",
            "blind_mean",
            "smd",
            "abs_smd",
        ]
    ].to_string(
        index=False
    )
)

print(
    "\nEta quartiles:"
)

print(
    quartile_table
)

if (
    balance_df[
        "abs_smd"
    ].max()
    <= 0.20
):
    print(
        "\nAll three balance variables have |SMD| <= 0.20."
    )
else:
    print(
        "\nWARNING: at least one balance variable has |SMD| > 0.20."
    )


# ============================================================
# SAVE FROZEN FILES
# ============================================================

dev_path = (
    OUTPUT_DIR
    / f"development_eta.csv"
)

blind_path = (
    OUTPUT_DIR
    / f"blind_validation_eta.csv"
)

manifest_path = (
    OUTPUT_DIR
    / "frozen_split_manifest.csv"
)

balance_path = (
    OUTPUT_DIR
    / "frozen_split_balance.csv"
)

summary_path = (
    OUTPUT_DIR
    / "frozen_split_summary.csv"
)

quartile_path = (
    OUTPUT_DIR
    / "frozen_split_eta_quartile_counts.csv"
)

candidates_path = (
    OUTPUT_DIR
    / "candidate_split_balance_rankings.csv"
)


dev_df.to_csv(
    dev_path,
    index=False,
)

blind_df.to_csv(
    blind_path,
    index=False,
)

frozen_all[
    [
        subject_id_col,
        "original_row_index",
        "sample_set",
        "eta_split",
        "eta_quartile",
        SUVR_COL,
        CENTILOID_COL,
        tracer_col,
        CERAD_COL,
        MMSE_COL,
        PTAU_COL,
        "z_centiloid",
        "z_cerad_severity",
    ]
].to_csv(
    manifest_path,
    index=False,
)

balance_df.to_csv(
    balance_path,
    index=False,
)

summary.to_csv(
    summary_path,
    index=False,
)

quartile_table.to_csv(
    quartile_path
)

candidate_df.to_csv(
    candidates_path,
    index=False,
)

clinical_results_all.to_csv(
    OUTPUT_DIR / "eta_clinical_biomarker_spearman_results.csv",
    index=False,
)


print(
    "\nSaved frozen split files to:"
)

print(
    OUTPUT_DIR.resolve()
)

# print(
#     "\nIMPORTANT: Do not re-run split selection based on EEG validation results."
# )

# print(
#     f"Use development_{N_DEV}.csv for all repeated-CV EEG development/tuning."
# )

# print(
#     f"Use blind_validation_{N_BLIND}.csv only once after the EEG pipeline is frozen."
# )
