# -*- coding: utf-8 -*-
"""
Subject-level ssVEP visualization from pre-epoched MNE FIF files.

For each subject:
  1. Selects and pools all trials from s1, s2, and s3 (not s1dim/s2dim/s3dim).
  2. Computes one grand evoked response across the pooled trials.
  3. Creates ONE figure containing:
       - Time-domain response at O1 and O2
       - Frequency-domain amplitude spectra at O1 and O2
       - Two scalp topographies of spectral amplitude at 10 and 11 Hz
  4. Labels the figure with subject ID, cohort, CERAD score, and pooled trial count.

The time-domain plot, FFT, and topomaps use the 2.0-4.4 s interval.
The FFT and topomaps are calculated from the pooled-condition averaged evoked
response, not from the average of individual-trial power spectra.
"""

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne


# =============================================================================
# CONFIGURATION — EDIT THESE PATHS
# =============================================================================
PROJECT_DIR = Path(r"C:\Users\user\GitHub\clean_repo")

EPOCHS_DIR = PROJECT_DIR / "data_fif/combined_pre_post_0.5"
DEVELOPMENT_CSV = PROJECT_DIR / "development_eta_3JL_included.csv"
BLIND_CSV = PROJECT_DIR / "blind_validation_eta_15399_included.csv"
OUTPUT_DIR = PROJECT_DIR / "output/ssvep_O1_O2_combined_pre_post_0.5"

SUBJECT_ID_COLUMN = "sub_id"
CERAD_COLUMN = "cerad_total_score"
CL_COLUMN = "cl"
COHORT_COLUMN = None           # optional; e.g. "cohort"

# If cohort is not in the CSV:
# IDs beginning with "120" -> "120 (hitlab)"; all others -> "Study 1 (LMU)".
INFER_COHORT_FROM_ID = True

CHANNELS = ("O1", "O2")

# Only these three conditions are pooled. Dim conditions are intentionally excluded.
CONDITIONS_TO_AVERAGE = ("s1", "s2", "s3")

# Frequency analysis interval (seconds relative to stimulus onset).
SSVEP_TMIN = 2.0
SSVEP_TMAX = 4.4
FREQ_MIN = 1.0
FREQ_MAX = 30.0
TOPO_MAP_FREQUENCIES = (9.0, 10.0, 11.0)  # target frequencies used for topomaps

REMOVE_MEAN_BEFORE_FFT = True

DPI = 180
SHOW_PLOTS = False


# =============================================================================
# CSV / SUBJECT-ID HELPERS
# =============================================================================
def read_csv_safely(path):
    errors = []
    for encoding in ("utf-8-sig", "utf-8", "cp950", "big5", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except Exception as exc:
            errors.append(f"{encoding}: {exc}")
    raise RuntimeError(f"Could not read {path}\n" + "\n".join(errors))


def find_column(df, requested, candidates, description, required=True):
    if requested:
        if requested not in df.columns:
            raise KeyError(
                f"{description} column '{requested}' not found. "
                f"Available columns: {list(df.columns)}"
            )
        return requested

    lower_to_original = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_to_original:
            return lower_to_original[candidate.lower()]

    if required:
        raise KeyError(
            f"Could not auto-detect the {description} column. "
            f"Please set it in CONFIG. Available columns: {list(df.columns)}"
        )
    return None


def normalize_id(value):
    if pd.isna(value):
        return ""
    text = str(value).strip()
    text = re.sub(r"\.0$", "", text)
    return re.sub(r"[^A-Za-z0-9]", "", text).upper()


def load_subject_table():
    frames = []
    for csv_path, source_key in (
        (DEVELOPMENT_CSV, "development"),
        (BLIND_CSV, "blind"),
    ):
        if not csv_path.exists():
            raise FileNotFoundError(f"Subject CSV not found: {csv_path}")

        df = read_csv_safely(csv_path)
        id_col = find_column(
            df, SUBJECT_ID_COLUMN,
            ("sub_id", "subject_id", "subject", "participant_id", "id"),
            "subject ID",
        )
        cerad_col = find_column(
            df, CERAD_COLUMN,
            ("cerad_total_score", "cerad_score", "cerad_total", "cerad"),
            "CERAD score",
        )
        cl_col = find_column(
            df, CL_COLUMN,
            ("cl"), "CL score",
        )
        cohort_col = find_column(
            df, COHORT_COLUMN,
            ("cohort", "study", "dataset", "site", "group"),
            "cohort", required=False,
        )

        out = pd.DataFrame({
            "subject_id": df[id_col].astype(str).str.strip(),
            "cerad_score": df[cerad_col],
            "cl_score": df[cl_col],
        })
        if cohort_col:
            out["cohort"] = df[cohort_col].astype(str).str.strip()
        elif INFER_COHORT_FROM_ID:
            out["cohort"] = out["subject_id"].map(
                lambda x: "120 (hitlab)" if normalize_id(x).startswith("120")
                else "Study 1 (LMU)"
            )

        out["source_csv"] = csv_path.name
        out["id_norm"] = out["subject_id"].map(normalize_id)
        frames.append(out)

    subjects = pd.concat(frames, ignore_index=True)
    subjects = subjects[subjects["id_norm"] != ""].copy()

    duplicated = subjects[subjects["id_norm"].duplicated(keep=False)]
    if not duplicated.empty:
        print("[WARNING] Duplicate subject IDs across/in CSV files:")
        print(duplicated[["subject_id", "cohort", "source_csv"]].to_string(index=False))
        subjects = subjects.drop_duplicates("id_norm", keep="first")

    return subjects


# =============================================================================
# EPOCH FILE DISCOVERY / MATCHING
# =============================================================================
def discover_epoch_files():
    """
    Find epoch FIF files, excluding follow-up (FU) data.

    Examples:
        A019/A019_ALL_epo.fif       -> KEEP
        A019_FU/A019_FU_ALL_epo.fif -> EXCLUDE
    """
    if not EPOCHS_DIR.exists():
        raise FileNotFoundError(
            f"Epoch directory not found: {EPOCHS_DIR}"
        )

    def is_followup_file(path):
        """
        Identify FU as a separate filename/folder token.
        Examples matched: A019_FU, A019-FU, A019_FU_ALL_epo.fif
        """
        for part in path.parts:
            if re.search(
                r"(?:^|[_-])FU(?:[_-]|\.)",
                part,
                flags=re.IGNORECASE
            ):
                return True
        return False

    # Find epoch FIF files, excluding all FU files and folders.
    files = sorted(
        p for p in EPOCHS_DIR.rglob("*")
        if p.is_file()
        and "epo.fif" in p.name.lower()
        and not is_followup_file(p)
    )

    return files

def match_epoch_files(subjects, epoch_files):
    matched = {sid: [] for sid in subjects["id_norm"]}
    unmatched_files = []

    for path in epoch_files:
        path_norm = normalize_id(str(path))
        candidates = [sid for sid in matched if sid and sid in path_norm]
        if not candidates:
            unmatched_files.append(path)
            continue
        best = max(candidates, key=len)
        matched[best].append(path)

    return matched, unmatched_files


def choose_epoch_file(paths):
    """
    Choose the original (non-follow-up) epoch file.
    FU files are excluded even if they somehow reach this function.
    """
    if not paths:
        return None

    # Exclude follow-up files based on both folder and filename.
    non_fu_paths = []

    for p in paths:
        is_fu = any(
            re.search(
                r"(?:^|[_-])FU(?:[_-]|\.)",
                part,
                flags=re.IGNORECASE
            )
            for part in p.parts
        )

        if not is_fu:
            non_fu_paths.append(p)

    if not non_fu_paths:
        print("[WARNING] Only FU epoch files found; skipping subject.")
        return None

    if len(non_fu_paths) == 1:
        return non_fu_paths[0]

    print("[WARNING] Multiple non-FU epoch files matched this subject:")
    for p in non_fu_paths:
        print("   ", p)

    print("         Using:", non_fu_paths[0])
    return non_fu_paths[0]


# =============================================================================
# CONDITION SELECTION / SIGNAL PROCESSING
# =============================================================================
def canonical_condition(label):
    text = str(label).strip().lower()
    text = text.replace("\\", "/").split("/")[-1]
    return text.replace(" ", "")


def select_pooled_epochs(epochs):
    """
    Return a single Epochs object containing all s1, s2 and s3 trials.

    When metadata['label'] is available, it is used to identify trials.
    Otherwise, event_id names and event codes are used.
    """
    wanted = set(CONDITIONS_TO_AVERAGE)

    if epochs.metadata is not None and "label" in epochs.metadata.columns:
        labels = epochs.metadata["label"].map(canonical_condition)
        mask = labels.isin(wanted).to_numpy()
    else:
        wanted_codes = {
            int(event_code)
            for event_name, event_code in epochs.event_id.items()
            if canonical_condition(event_name) in wanted
        }
        if not wanted_codes:
            available = list(epochs.event_id.keys())
            raise ValueError(
                f"Could not find {CONDITIONS_TO_AVERAGE} in epochs.event_id. "
                f"Available event labels: {available}"
            )
        mask = np.isin(epochs.events[:, 2], list(wanted_codes))

    if not np.any(mask):
        labels_found = (
            sorted(set(epochs.metadata["label"].dropna().map(canonical_condition)))
            if epochs.metadata is not None and "label" in epochs.metadata.columns
            else list(epochs.event_id.keys())
        )
        raise ValueError(
            f"No trials found for {CONDITIONS_TO_AVERAGE}. "
            f"Conditions available: {labels_found}"
        )

    pooled = epochs[mask]
    if len(pooled) == 0:
        raise ValueError("The pooled s1/s2/s3 Epochs object is empty.")

    return pooled


def amplitude_spectrum(signal, times, sfreq):
    """Single-sided amplitude spectrum of an averaged evoked signal."""
    signal = np.asarray(signal, dtype=float)
    times = np.asarray(times, dtype=float)

    mask = (times >= SSVEP_TMIN) & (times <= SSVEP_TMAX)
    x = signal[mask]
    if len(x) < 8:
        raise ValueError(
            f"Only {len(x)} samples in FFT window {SSVEP_TMIN}-{SSVEP_TMAX}s."
        )

    if REMOVE_MEAN_BEFORE_FFT:
        x = x - np.mean(x)

    taper = np.hanning(len(x))
    coherent_gain = taper.sum()
    spectrum = np.abs(np.fft.rfft(x * taper)) * (2.0 / coherent_gain)

    if len(spectrum) > 1:
        if len(x) % 2 == 0:
            spectrum[1:-1] *= 2.0
        else:
            spectrum[1:] *= 2.0

    freqs = np.fft.rfftfreq(len(x), d=1.0 / sfreq)
    keep = (freqs >= FREQ_MIN) & (freqs <= FREQ_MAX)
    return freqs[keep], spectrum[keep] * 1e6


def safe_score_text(value):
    if pd.isna(value) or str(value).strip() == "":
        return "NA"
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return str(value)


def get_eeg_picks(evoked):
    """Return EEG channel indices, excluding bad channels."""
    picks = mne.pick_types(
        evoked.info, meg=False, eeg=True, eog=False, ecg=False,
        stim=False, exclude="bads"
    )
    if len(picks) < 3:
        raise ValueError(
            f"Need at least 3 good EEG channels for a topomap; found {len(picks)}."
        )
    return picks


# =============================================================================
# PLOTTING — ONE COMBINED FIGURE PER SUBJECT
# =============================================================================
def plot_subject(epochs, subject_row, output_dir):
    subject_id = str(subject_row["subject_id"])
    cohort = str(subject_row["cohort"])
    cerad = safe_score_text(subject_row["cerad_score"])
    title_label = f"ID: {subject_id} | Cohort: {cohort} | CERAD: {cerad}"

    missing_channels = [ch for ch in CHANNELS if ch not in epochs.ch_names]
    if missing_channels:
        raise ValueError(
            f"Missing required channel(s) {missing_channels}. "
            f"Available channels: {epochs.ch_names}"
        )

    pooled_epochs = select_pooled_epochs(epochs)
    n_epochs = len(pooled_epochs)

    # Average all selected s1+s2+s3 trials together, once per subject.
    evoked = pooled_epochs.average()
    sfreq = float(evoked.info["sfreq"])
    times = evoked.times

    # Restrict the displayed time-domain waveform to the same 2.0-4.4 s
    # interval used for the FFT and topographic spectral estimates.
    time_mask = (times >= SSVEP_TMIN) & (times <= SSVEP_TMAX)
    if np.count_nonzero(time_mask) < 2:
        raise ValueError(
            f"Not enough time samples between {SSVEP_TMIN}-{SSVEP_TMAX} s."
        )

    # Calculate spectra for all EEG channels once. These values are used
    # both for the O1/O2 frequency plot and the 10/11 Hz scalp maps.
    eeg_picks = get_eeg_picks(evoked)
    eeg_info = mne.pick_info(evoked.info, eeg_picks, copy=True)

    channel_spectra = {}
    for pick in eeg_picks:
        channel_name = evoked.ch_names[pick]
        channel_spectra[channel_name] = amplitude_spectrum(
            evoked.data[pick], times, sfreq
        )

    spectra = {
        channel: channel_spectra[channel]
        for channel in CHANNELS
    }

    # Topographic amplitude at 10 and 11 Hz, interpolated from the FFT bins.
    topomap_frequencies = TOPO_MAP_FREQUENCIES
    topomap_values = {}
    for target_freq in topomap_frequencies:
        values = []
        for pick in eeg_picks:
            freqs, amplitudes = channel_spectra[evoked.ch_names[pick]]
            if len(freqs) == 0:
                raise ValueError("No frequency bins available for topomap.")
            values.append(float(np.interp(target_freq, freqs, amplitudes)))
        topomap_values[target_freq] = np.asarray(values)

    # Use the same color scale for both maps so 10 Hz and 11 Hz amplitudes
    # can be visually compared within a subject.
    all_topo_values = np.concatenate(list(topomap_values.values()))
    color_vmin = float(np.min(all_topo_values))
    color_vmax = float(np.max(all_topo_values))
    if np.isclose(color_vmin, color_vmax):
        pad = max(abs(color_vmin) * 0.05, 1e-6)
        color_vmin -= pad
        color_vmax += pad

    # Layout: three topomaps across the top; time and frequency plots below.
    fig = plt.figure(figsize=(18, 11), constrained_layout=True)
    gs = fig.add_gridspec(2, 6, height_ratios=(1.15, 1.0))

    ax_topo_9 = fig.add_subplot(gs[0, 0:2])
    ax_topo_10 = fig.add_subplot(gs[0, 2:4])
    ax_topo_11 = fig.add_subplot(gs[0, 4:6])
    ax_time = fig.add_subplot(gs[1, 0:3])
    ax_freq = fig.add_subplot(gs[1, 3:6])

    # ---------------------- Topomaps (top row) ----------------------
    topo_axes = {
        9.0: ax_topo_9,
        10.0: ax_topo_10,
        11.0: ax_topo_11,
    }
    topo_images = []

    for target_freq, ax_topo in topo_axes.items():
        image, _ = mne.viz.plot_topomap(
            topomap_values[target_freq],
            eeg_info,
            axes=ax_topo,
            show=False,
            contours=6,
            cmap="RdBu_r",  # low amplitude = blue; high amplitude = red
            vlim=(color_vmin, color_vmax),
        )
        topo_images.append(image)
        ax_topo.set_title(
            f"Scalp topography — {target_freq:g} Hz amplitude"
        )

    cbar = fig.colorbar(
        topo_images[0],
        ax=[ax_topo_9, ax_topo_10, ax_topo_11],
        shrink=0.82,
        pad=0.03,
    )
    cbar.set_label("Spectral amplitude (µV) — shared scale")

    # ---------------------- Time domain (bottom left) ----------------------
    for channel in CHANNELS:
        ch_idx = evoked.ch_names.index(channel)
        ax_time.plot(
            times[time_mask],
            evoked.data[ch_idx][time_mask] * 1e6,
            linewidth=1.6,
            label=channel,
        )

    ax_time.axhline(0, color="gray", linewidth=0.6, alpha=0.5)
    ax_time.set_xlim(SSVEP_TMIN, SSVEP_TMAX)
    ax_time.set_title("Time domain — pooled s1 + s2 + s3")
    ax_time.set_xlabel("Time from stimulus onset (s)")
    ax_time.set_ylabel("Amplitude (µV)")
    ax_time.grid(True, alpha=0.25)
    ax_time.legend(loc="best", fontsize=9)

    # ---------------------- Frequency domain (bottom right) ----------------------
    for channel in CHANNELS:
        freqs, amp_uv = spectra[channel]
        ax_freq.plot(freqs, amp_uv, linewidth=1.6, label=channel)

    for target_freq in topomap_frequencies:
        ax_freq.axvline(
            target_freq,
            linestyle="--",
            linewidth=1.0,
            alpha=0.8,
            label=f"{target_freq:g} Hz",
        )

    ax_freq.set_xlim(FREQ_MIN, FREQ_MAX)
    ax_freq.set_title("Frequency domain — pooled evoked response")
    ax_freq.set_xlabel("Frequency (Hz)")
    ax_freq.set_ylabel("Amplitude (µV)")
    ax_freq.grid(True, alpha=0.25)
    ax_freq.legend(loc="best", fontsize=9)

    fig.suptitle(
        f"Subject-level ssVEP response | pooled s1 + s2 + s3 "
        f"(n={n_epochs}) | analysis window {SSVEP_TMIN:g}-{SSVEP_TMAX:g} s\n"
        f"{title_label}",
        fontsize=14,
    )

    output_path = output_dir / f"{normalize_id(subject_id)}_ssvep_combined.png"
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")

    # Record the largest spectral peak and amplitudes at both target frequencies.
    peak_results = []
    for channel, (freqs, amp_uv) in spectra.items():
        peak_idx = int(np.argmax(amp_uv))
        band_mask = (freqs >= 9.0) & (freqs <= 11.0)
        if not np.any(band_mask):
            raise ValueError("No FFT frequency bins fall within 9-11 Hz.")
        band_freqs = freqs[band_mask]
        band_amplitudes = amp_uv[band_mask]
        band_peak_idx = int(np.argmax(band_amplitudes))

        row = {
            "subject_id": subject_id,
            "cohort": cohort,
            "cerad_score": subject_row["cerad_score"],
            "cl_score": subject_row["cl_score"],
            "channel": channel,
            "conditions_pooled": "+".join(CONDITIONS_TO_AVERAGE),
            "n_epochs_pooled": n_epochs,
            "peak_frequency_hz": float(freqs[peak_idx]),
            "peak_amplitude_uv": float(amp_uv[peak_idx]),
            "max_amplitude_9_11hz_uv": float(band_amplitudes[band_peak_idx]),
            "frequency_at_max_amplitude_9_11hz": float(band_freqs[band_peak_idx]),
            "fft_window_start_s": SSVEP_TMIN,
            "fft_window_end_s": SSVEP_TMAX,
        }
        for target_freq in topomap_frequencies:
            row[f"amplitude_at_{target_freq:g}hz_uv"] = float(
                np.interp(target_freq, freqs, amp_uv)
            )
        peak_results.append(row)

    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

    return peak_results, output_path, n_epochs


# =============================================================================
# CERAD QUARTILES AND COHORT-WISE FFT AMPLITUDE COMPARISON
# =============================================================================
def percentile_to_quartile(percentile):
    if percentile <= 0.25:
        return "Q4"
    if percentile <= 0.50:
        return "Q3"
    if percentile <= 0.75:
        return "Q2"
    return "Q1"
    
def add_cerad_quartiles(subject_results, all_subjects):
    """
    Assign Q1-Q4 using CERAD scores from every subject in the two metadata
    CSVs, pooled across cohorts (including subjects without usable EEG files).
    Q1 is the lowest CERAD quartile; Q4 is the highest.
    Tied CERAD scores receive the same percentile rank.
    """
    results = subject_results.copy()

    # Use the complete metadata table to define the CERAD distribution.
    # This prevents missing/unusable EEG files from changing quartile cutoffs.
    subject_scores = all_subjects[
        ["subject_id", "cohort", "cerad_score"]
    ].copy()
    subject_scores["cerad_score_numeric"] = pd.to_numeric(
        subject_scores["cerad_score"], errors="coerce"
    )
    subject_scores = (
        subject_scores[
            ["subject_id", "cohort", "cerad_score_numeric"]
        ]
        .drop_duplicates(subset=["subject_id", "cohort"])
        .dropna(subset=["cerad_score_numeric"])
        .copy()
    )
    if len(subject_scores) < 4:
        raise ValueError(
            "At least four subjects with numeric CERAD scores are required "
            "to assign Q1-Q4."
        )

    # Calculate CERAD percentile across both cohorts together.
    subject_scores["cerad_percentile"] = subject_scores[
        "cerad_score_numeric"
    ].rank(method="average", pct=True)

    subject_scores["CERAD_quartile"] = subject_scores[
        "cerad_percentile"
    ].map(percentile_to_quartile)

    return results.merge(
        subject_scores[
            ["subject_id", "cohort", "cerad_percentile", "CERAD_quartile"]
        ],
        on=["subject_id", "cohort"],
        how="left",
        validate="many_to_one",
    )

def to_quartile(percentile):
    if percentile <= 0.25:
        return "Q4"
    if percentile <= 0.50:
        return "Q3"
    if percentile <= 0.75:
        return "Q2"
    return "Q1"

def plot_fft_amplitude_by_cerad_quartile(subject_results, all_subjects, output_dir):
    """
    Plot subject-level maximum FFT amplitude in 9-11 Hz against pooled
    CERAD quartiles. O1 and O2 are shown in separate panels. Cohorts have
    distinct colors; dots are subjects and offset diamonds are cohort means
    with SEM error bars.
    """
    data = add_cerad_quartiles(subject_results, all_subjects)
    data = data.dropna(
        subset=["cerad_percentile", "CERAD_quartile", "max_amplitude_9_11hz_uv"]
    ).copy()

    if data.empty:
        raise ValueError("No valid rows available for quartile plotting.")

    subject_csv = output_dir / "ssvep_9_11hz_max_amplitude_by_subject.csv"
    data.to_csv(subject_csv, index=False, encoding="utf-8-sig")

    quartile_order = ["Q1", "Q2", "Q3", "Q4"]
    cohorts = sorted(data["cohort"].dropna().astype(str).unique())
    palette = plt.get_cmap("tab10")
    cohort_colors = {
        cohort: palette(i % 10) for i, cohort in enumerate(cohorts)
    }

    # CERAD score range in each quartile, based on ALL subjects in both CSVs,
    # including subjects whose EEG file was missing or could not be processed.
    all_cerad = all_subjects[["subject_id", "cohort", "cerad_score"]].copy()
    all_cerad["cerad_score_numeric"] = pd.to_numeric(
        all_cerad["cerad_score"], errors="coerce"
    )
    all_cerad = (
        all_cerad.dropna(subset=["cerad_score_numeric"])
        .drop_duplicates(subset=["subject_id", "cohort"])
        .copy()
    )
    all_cerad["cerad_percentile"] = all_cerad[
        "cerad_score_numeric"
    ].rank(method="average", pct=True)

    all_cerad["CERAD_quartile"] = all_cerad["cerad_percentile"].map(to_quartile)
    quartile_ranges = (
        all_cerad.groupby("CERAD_quartile")["cerad_score_numeric"]
        .agg(["min", "max"])
    )

    tick_labels = []
    for quartile in quartile_order:
        if quartile in quartile_ranges.index:
            low = quartile_ranges.loc[quartile, "min"]
            high = quartile_ranges.loc[quartile, "max"]
            if np.isclose(low, high):
                range_text = f"{low:g}"
            else:
                range_text = f"{low:g}–{high:g}"
        else:
            range_text = "no data"
        tick_labels.append(f"{quartile}\n({range_text})")

    fig, axes = plt.subplots(
        1, 2, figsize=(15, 7), sharey=True, constrained_layout=True
    )
    rng = np.random.default_rng(2026)

    # Keep individual-subject dots around the quartile center. Shift cohort
    # means to the right, with a small extra separation between cohorts.
    mean_base_offset = 0.17
    mean_cohort_separation = 0.10

    for ax, channel in zip(axes, CHANNELS):
        channel_data = data[data["channel"] == channel].copy()

        for cohort_index, cohort in enumerate(cohorts):
            for q_index, quartile in enumerate(quartile_order):
                subset = channel_data[
                    (channel_data["cohort"].astype(str) == cohort)
                    & (channel_data["CERAD_quartile"] == quartile)
                ]
                if subset.empty:
                    continue

                jitter = rng.uniform(-0.09, 0.09, size=len(subset))
                ax.scatter(
                    q_index + jitter,
                    subset["max_amplitude_9_11hz_uv"],
                    color=cohort_colors[cohort],
                    alpha=0.72,
                    s=42,
                    edgecolors="white",
                    linewidths=0.5,
                    label=f"{cohort} subjects" if q_index == 0 else None,
                    zorder=2,
                )

                values = subset["max_amplitude_9_11hz_uv"].astype(float)
                group_mean = float(values.mean())
                n_subjects = int(values.count())
                group_sem = (
                    float(values.std(ddof=1) / np.sqrt(n_subjects))
                    if n_subjects > 1 else 0.0
                )

                mean_x = (
                    q_index + mean_base_offset
                    + cohort_index * mean_cohort_separation
                )

                # SEM error bar and diamond mean marker.
                ax.errorbar(
                    mean_x,
                    group_mean,
                    yerr=group_sem,
                    fmt="D",
                    color=cohort_colors[cohort],
                    markerfacecolor=cohort_colors[cohort],
                    markeredgecolor="black",
                    markeredgewidth=0.8,
                    markersize=8,
                    elinewidth=1.4,
                    capsize=4,
                    linestyle="none",
                    label=f"{cohort} mean ± SEM" if q_index == 0 else None,
                    zorder=5,
                )

        ax.set_title(f"{channel}")
        ax.set_xticks(range(len(quartile_order)))
        ax.set_xticklabels(tick_labels)
        ax.set_xlim(-0.35, len(quartile_order) - 0.35)
        ax.set_xlabel("CERAD quartile (score range)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, loc="best")

    axes[0].set_ylabel("Maximum FFT amplitude in 9–11 Hz (µV)")
    fig.suptitle(
        "Subject-level ssVEP amplitude by CERAD quartile and cohort\n"
        "Dots = individual subjects; diamonds/error bars = cohort mean ± SEM",
        fontsize=13,
    )

    plot_path = output_dir / "ssvep_9_11hz_max_amplitude_by_cerad_quartile.png"
    fig.savefig(plot_path, dpi=DPI, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

    # Save cohort × quartile × channel mean, SD, SEM, and sample size.
    mean_table = (
        data.groupby(["cohort", "CERAD_quartile", "channel"], observed=True)
        ["max_amplitude_9_11hz_uv"]
        .agg(subject_mean_uv="mean", subject_sd_uv="std", n_subjects="count")
        .reset_index()
    )
    mean_table["subject_sem_uv"] = (
        mean_table["subject_sd_uv"] / np.sqrt(mean_table["n_subjects"])
    )

    # Add the CERAD score range used for each quartile to the summary table.
    range_lookup = {
        quartile: (float(row["min"]), float(row["max"]))
        for quartile, row in quartile_ranges.iterrows()
    }
    mean_table["cerad_min_in_quartile"] = mean_table["CERAD_quartile"].map(
        lambda q: range_lookup.get(q, (np.nan, np.nan))[0]
    )
    mean_table["cerad_max_in_quartile"] = mean_table["CERAD_quartile"].map(
        lambda q: range_lookup.get(q, (np.nan, np.nan))[1]
    )

    mean_csv = output_dir / "ssvep_9_11hz_max_amplitude_group_means.csv"
    mean_table.to_csv(mean_csv, index=False, encoding="utf-8-sig")

    print("\nCERAD score ranges by quartile (all subjects, both cohorts):")
    for quartile, label in zip(quartile_order, tick_labels):
        print(f"  {label.replace(chr(10), ' ')}")
    print(f"Subject-level quartile data: {subject_csv}")
    print(f"Group means and SEM: {mean_csv}")
    print(f"Quartile plot: {plot_path}")

    return data, mean_table, plot_path

# =========================
# CENTILOID
# =========================
def add_cl_quartiles(subject_results, all_subjects):

    results = subject_results.copy()

    # Use the complete metadata table to define the CERAD distribution.
    # This prevents missing/unusable EEG files from changing quartile cutoffs.
    subject_scores = all_subjects[
        ["subject_id", "cohort", "cl_score"]
    ].copy()
    subject_scores["cl_score_numeric"] = pd.to_numeric(
        subject_scores["cl_score"], errors="coerce"
    )
    subject_scores = (
        subject_scores[
            ["subject_id", "cohort", "cl_score_numeric"]
        ]
        .drop_duplicates(subset=["subject_id", "cohort"])
        .dropna(subset=["cl_score_numeric"])
        .copy()
    )
    if len(subject_scores) < 4:
        raise ValueError(
            "At least four subjects with numeric Centiloid scores are required "
            "to assign Q1-Q4."
        )

    # Calculate CERAD percentile across both cohorts together.
    subject_scores["cl_percentile"] = subject_scores[
        "cl_score_numeric"
    ].rank(method="average", pct=True)

    subject_scores["CL_quartile"] = subject_scores[
        "cl_percentile"
    ].map(percentile_to_quartile)

    return results.merge(
        subject_scores[
            ["subject_id", "cohort", "cl_percentile", "CL_quartile"]
        ],
        on=["subject_id", "cohort"],
        how="left",
        validate="many_to_one",
    )


def plot_fft_amplitude_by_cl_quartile(subject_results, all_subjects, output_dir):

    data = add_cl_quartiles(subject_results, all_subjects)
    data = data.dropna(
        subset=["cl_percentile", "CL_quartile", "max_amplitude_9_11hz_uv"]
    ).copy()

    if data.empty:
        raise ValueError("No valid rows available for quartile plotting.")

    subject_csv = output_dir / "ssvep_9_11hz_max_amplitude_by_subject_cl.csv"
    data.to_csv(subject_csv, index=False, encoding="utf-8-sig")

    quartile_order = ["Q1", "Q2", "Q3", "Q4"]
    cohorts = sorted(data["cohort"].dropna().astype(str).unique())
    palette = plt.get_cmap("tab10")
    cohort_colors = {
        cohort: palette(i % 10) for i, cohort in enumerate(cohorts)
    }

    # CERAD score range in each quartile, based on ALL subjects in both CSVs,
    # including subjects whose EEG file was missing or could not be processed.
    all_cl = all_subjects[["subject_id", "cohort", "cl_score"]].copy()
    all_cl["cl_score_numeric"] = pd.to_numeric(
        all_cl["cl_score"], errors="coerce"
    )
    all_cl = (
        all_cl.dropna(subset=["cl_score_numeric"])
        .drop_duplicates(subset=["subject_id", "cohort"])
        .copy()
    )
    all_cl["cl_percentile"] = all_cl[
        "cl_score_numeric"
    ].rank(method="average", pct=True)

    all_cl["CL_quartile"] = all_cl["cl_percentile"].map(to_quartile)
    quartile_ranges = (
        all_cl.groupby("CL_quartile")["cl_score_numeric"]
        .agg(["min", "max"])
    )

    tick_labels = []
    for quartile in quartile_order:
        if quartile in quartile_ranges.index:
            low = quartile_ranges.loc[quartile, "min"]
            high = quartile_ranges.loc[quartile, "max"]
            if np.isclose(low, high):
                range_text = f"{low:g}"
            else:
                range_text = f"{low:g}–{high:g}"
        else:
            range_text = "no data"
        tick_labels.append(f"{quartile}\n({range_text})")

    fig, axes = plt.subplots(
        1, 2, figsize=(15, 7), sharey=True, constrained_layout=True
    )
    rng = np.random.default_rng(2026)

    # Keep individual-subject dots around the quartile center. Shift cohort
    # means to the right, with a small extra separation between cohorts.
    mean_base_offset = 0.17
    mean_cohort_separation = 0.10

    for ax, channel in zip(axes, CHANNELS):
        channel_data = data[data["channel"] == channel].copy()

        for cohort_index, cohort in enumerate(cohorts):
            for q_index, quartile in enumerate(quartile_order):
                subset = channel_data[
                    (channel_data["cohort"].astype(str) == cohort)
                    & (channel_data["CL_quartile"] == quartile)
                ]
                if subset.empty:
                    continue

                jitter = rng.uniform(-0.09, 0.09, size=len(subset))
                ax.scatter(
                    q_index + jitter,
                    subset["max_amplitude_9_11hz_uv"],
                    color=cohort_colors[cohort],
                    alpha=0.72,
                    s=42,
                    edgecolors="white",
                    linewidths=0.5,
                    label=f"{cohort} subjects" if q_index == 0 else None,
                    zorder=2,
                )

                values = subset["max_amplitude_9_11hz_uv"].astype(float)
                group_mean = float(values.mean())
                n_subjects = int(values.count())
                group_sem = (
                    float(values.std(ddof=1) / np.sqrt(n_subjects))
                    if n_subjects > 1 else 0.0
                )

                mean_x = (
                    q_index + mean_base_offset
                    + cohort_index * mean_cohort_separation
                )

                # SEM error bar and diamond mean marker.
                ax.errorbar(
                    mean_x,
                    group_mean,
                    yerr=group_sem,
                    fmt="D",
                    color=cohort_colors[cohort],
                    markerfacecolor=cohort_colors[cohort],
                    markeredgecolor="black",
                    markeredgewidth=0.8,
                    markersize=8,
                    elinewidth=1.4,
                    capsize=4,
                    linestyle="none",
                    label=f"{cohort} mean ± SEM" if q_index == 0 else None,
                    zorder=5,
                )

        ax.set_title(f"{channel}")
        ax.set_xticks(range(len(quartile_order)))
        ax.set_xticklabels(tick_labels)
        ax.set_xlim(-0.35, len(quartile_order) - 0.35)
        ax.set_xlabel("CL quartile (score range)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, loc="best")

    axes[0].set_ylabel("Maximum FFT amplitude in 9–11 Hz (µV)")
    fig.suptitle(
        "Subject-level ssVEP amplitude by CL quartile and cohort\n"
        "Dots = individual subjects; diamonds/error bars = cohort mean ± SEM",
        fontsize=13,
    )

    plot_path = output_dir / "ssvep_9_11hz_max_amplitude_by_cl_quartile.png"
    fig.savefig(plot_path, dpi=DPI, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

    # Save cohort × quartile × channel mean, SD, SEM, and sample size.
    mean_table = (
        data.groupby(["cohort", "CL_quartile", "channel"], observed=True)
        ["max_amplitude_9_11hz_uv"]
        .agg(subject_mean_uv="mean", subject_sd_uv="std", n_subjects="count")
        .reset_index()
    )
    mean_table["subject_sem_uv"] = (
        mean_table["subject_sd_uv"] / np.sqrt(mean_table["n_subjects"])
    )

    # Add the CERAD score range used for each quartile to the summary table.
    range_lookup = {
        quartile: (float(row["min"]), float(row["max"]))
        for quartile, row in quartile_ranges.iterrows()
    }
    mean_table["cl_min_in_quartile"] = mean_table["CL_quartile"].map(
        lambda q: range_lookup.get(q, (np.nan, np.nan))[0]
    )
    mean_table["cl_max_in_quartile"] = mean_table["CL_quartile"].map(
        lambda q: range_lookup.get(q, (np.nan, np.nan))[1]
    )

    mean_csv = output_dir / "ssvep_9_11hz_max_amplitude_group_means_cl.csv"
    mean_table.to_csv(mean_csv, index=False, encoding="utf-8-sig")

    print("\nCL score ranges by quartile (all subjects, both cohorts):")
    for quartile, label in zip(quartile_order, tick_labels):
        print(f"  {label.replace(chr(10), ' ')}")
    print(f"Subject-level quartile data: {subject_csv}")
    print(f"Group means and SEM: {mean_csv}")
    print(f"Quartile plot: {plot_path}")

    return data, mean_table, plot_path

# =============================================================================
# MAIN
# =============================================================================
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    subjects = load_subject_table()
    epoch_files = discover_epoch_files()
    matched, unmatched_files = match_epoch_files(subjects, epoch_files)

    print(f"\nSubjects in metadata CSVs: {len(subjects)}")
    print(f"Epoch FIF files found: {len(epoch_files)}")
    print(f"Conditions pooled: {', '.join(CONDITIONS_TO_AVERAGE)}")
    print(f"Topomap target frequencies: {', '.join(f'{f:g}' for f in TOPO_MAP_FREQUENCIES)} Hz")
    print(f"Output directory: {OUTPUT_DIR}\n")

    all_results = []
    run_log = []

    for _, subject_row in subjects.iterrows():
        sid = subject_row["subject_id"]
        sid_norm = subject_row["id_norm"]
        paths = matched.get(sid_norm, [])
        epoch_path = choose_epoch_file(paths)

        if epoch_path is None:
            message = "No matching epoch FIF file"
            print(f"[SKIP] {sid}: {message}")
            run_log.append({
                "subject_id": sid, "status": "SKIPPED", "message": message
            })
            continue

        print(f"\n[PROCESS] {sid} | {subject_row['cohort']} | {epoch_path}")
        try:
            epochs = mne.read_epochs(epoch_path, preload=True, verbose=False)
            results, figure_path, n_epochs = plot_subject(
                epochs, subject_row, OUTPUT_DIR
            )
            all_results.extend(results)
            run_log.append({
                "subject_id": sid,
                "status": "OK",
                "epoch_file": str(epoch_path),
                "n_epochs_pooled": n_epochs,
                "figure": str(figure_path),
                "message": "",
            })
            print(f"  Pooled trials (s1+s2+s3): {n_epochs}")
            print(f"  Saved: {figure_path.name}")
        except Exception as exc:
            warnings.warn(f"{sid}: {type(exc).__name__}: {exc}")
            run_log.append({
                "subject_id": sid,
                "status": "ERROR",
                "epoch_file": str(epoch_path),
                "message": f"{type(exc).__name__}: {exc}",
            })

    if all_results:
        results_df = pd.DataFrame(all_results)
        results_df.to_csv(
            OUTPUT_DIR / "ssvep_peak_summary.csv",
            index=False, encoding="utf-8-sig"
        )

        # try:
        #     plot_fft_amplitude_by_cerad_quartile(results_df, subjects, OUTPUT_DIR)
        # except Exception as exc:
        #     warnings.warn(
        #         "Could not create CERAD or CL quartile FFT amplitude analysis: "
        #         f"{type(exc).__name__}: {exc}"
        #     )

    pd.DataFrame(run_log).to_csv(
        OUTPUT_DIR / "ssvep_run_log.csv",
        index=False, encoding="utf-8-sig"
    )

    matched_ids = sum(bool(v) for v in matched.values())
    print("\n========== FINISHED ==========")
    print(f"Subjects with at least one matched epoch file: {matched_ids}/{len(subjects)}")
    print(f"Subjects successfully plotted: {sum(x['status'] == 'OK' for x in run_log)}")
    print(f"Subjects skipped/failed: {sum(x['status'] != 'OK' for x in run_log)}")
    print(f"Summary CSV: {OUTPUT_DIR / 'ssvep_peak_summary.csv'}")
    print(f"Run log CSV: {OUTPUT_DIR / 'ssvep_run_log.csv'}")

    if unmatched_files:
        print("\nEpoch files not matched to a subject row:")
        for path in unmatched_files:
            print("  ", path)
            
    return results_df, subjects

# =================================================
# MAIN
# =================================================

#if __name__ == "__main__":
results_df, subjects=main()
#plot_fft_amplitude_by_cerad_quartile(results_df, subjects, OUTPUT_DIR)
#plot_fft_amplitude_by_cl_quartile(results_df, subjects, OUTPUT_DIR)