# -*- coding: utf-8 -*-
"""
Created on Wed Oct 14 22:23:54 2026

@author: homei

Raw EEG (BrainVision) -> fif files, one subject per worker process.
The number of workers is chosen when the script runs, from the RAM free at that moment, the cores and the size of
each subject's recordings (core.utils_v10.run_memory_aware). Results are the same as processing the subjects one
after the other; each subject's printout appears as one block when it finishes.
"""

##Import utils after adding necessary paths
# from core.utils_20250421 import *
from core.utils_v10 import *

##Standard modules after the star import: utils_v10 exports `io` (= mne.io), which would replace the io module
import os
import io
import sys
import json
import time
import traceback
import importlib
import contextlib
import numpy as np
import mne
# import debugpy

##Define paths and initial variables (the environment variables FIF_DATA_FOLDER, FIF_DIR and FIF_OUTPUT_FOLDER,
##if set, replace them: worker processes see the same values)
data_folder = os.environ.get('FIF_DATA_FOLDER') or r"C:\Users\user\GitHub\clean_repo\data\Jerome" ##Folder for raw data files
fif_dir = os.environ.get('FIF_DIR') or r"C:\Users\user\GitHub\clean_repo\data_fif\combined_pre_post_0.5" ##Folder for fif files
# mon_path = 'standard_1020' ##for 24 ch converted files
output_folder = os.environ.get('FIF_OUTPUT_FOLDER') or os.path.join(fif_dir, "output_combined_pre_post_0.5") ##Folder for output files

##Strings to explicitly exclude from the list of data directories to consider
bad_names = ["CBSPSY", "place"]

##EEG analysis variables
erps = ['Stimulus/s1', 'Stimulus/s2', 'Stimulus/s3']
resampling_freq = 256 ##Resampling frequency
time_range = [-0.5, 5.0] #Full trial length in [tmin, tmax] format and seconds
evoked_range = [-0.5, 5.0] #Full trial length in [tmin, tmax] format and seconds
baseline_var = None ##Baseline correction: -200 to 0 ms
baseline_mode="combined_pre_post" # pre or pooled_iti (Use the last part of every ITI as a pooled baseline)
iti_duration=0.5
iti_baseline_duration=0.5 # the last x sec of each ITI

MIN_GOOD_PER_TYPE = 0 ##Minimum good epochs required for EACH of the 6 types (dim types only have ~9-13 trials)
band_freqs = [1, 40] ##Bandpass filter values
notch_freqs = [60,50] ##Notch filter values LMU's data was converetd and has 50HZ line noise, in usa 60 Hz
threshold = 200e-6 ##Threshold for bad channels in volts
eog_ch = ['Fp1'] ##EOG channel name(s)
MIN_REVERSAL_SSVEP=1
# epoch_sizes = [40]
# ssvep_range = [1.4, 4.4] #Time range of interest for SSVEP analysis (Seconds)
# ssvep_freq = 10 ##Frequency of SSVEP signal

##Parallel processing: None = as many worker processes as the free RAM and the physical cores allow.
##A number (or the environment variable FIF_MAX_WORKERS) sets an upper limit, e.g. 1 = one subject at a time.
MAX_WORKERS = None


def group_subject_files(vhdr_files, subj_IDs, subj_types):
    ##Consecutive files with the same subject ID and type belong to one subject (concatenated in that order)
    jobs = []
    for vhdr_file, subj_ID, subj_type in zip(vhdr_files, subj_IDs, subj_types):
        if jobs and jobs[-1]['subj_ID'] == subj_ID and jobs[-1]['subj_type'] == subj_type:
            jobs[-1]['files'].append(vhdr_file)
        else:
            jobs.append(dict(files=[vhdr_file], subj_ID=subj_ID, subj_type=subj_type))
    return jobs


def process_subject(job):
    ##Runs in a worker process: one subject from raw files to fif. Returns its printout and quality entry (None = skipped)
    log = io.StringIO()
    qual = None
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            qual = _process_subject(job['files'], job['subj_ID'], job['subj_type'])
        except MemoryError:  ##Out of memory: run_memory_aware retries the subject with fewer workers
            raise
        except Exception:
            print(f"[ERROR] {job['subj_ID']}: {traceback.format_exc()}")
            return dict(qual=None, log=log.getvalue(), error=True)
    return dict(qual=qual, log=log.getvalue(), error=False)


def _process_subject(files, subj_ID_raw, subj_type_raw):
    ##Load in the subject's files (import_eeg sets convert = 1 for 64-channel files; the last file's value is used)
    saved_raws = [] ##List to store raw data files
    saved_events = [] ##List to store event files
    for vhdr_file in files:
        raw, events, event_id, convert = import_eeg(vhdr_file)
        saved_raws.append(raw)
        saved_events.append(events)

    ##Concatenate files if there are multiple files for the same subject ID stored
    if len(saved_raws) > 1:
        raw, events = mne.concatenate_raws(raws=saved_raws, events_list=saved_events)
        print(f"Concatenated {len(saved_raws)} recording sessions for subject {subj_ID_raw}")
    del saved_raws, saved_events ##Free the separate recordings

    ##Preprocess raw EEG data
    shorted_pairs = find_shorted_channels(raw, erps, 4)
    if shorted_pairs:
        print(f'\nThe following channels appear to be shorted: {sorted(list(set([channel for pairs in shorted_pairs for channel in pairs])))}')

    ##copy=False: raw is filtered in place (not used afterwards), one full-rate copy less in memory
    eeg_f, events_f, fail_preprocess, bad_channels, raw_64_processed, eeg_clean = preprocess_raw_eeg(
                                                        raw, l_freq=0.1, l_freq_clean=1.0, h_freq=band_freqs[1],
                                                        notch_freq=notch_freqs[1] if convert == 1 else notch_freqs[0],
                                                        resampling_freq=resampling_freq, events=events,
                                                        eog_ch='0Z' if convert == 1 else 'Fp1', plot=0, convert=convert,
                                                        use_pca=True, copy=False)
    del raw, raw_64_processed
    subj_ID = str(subj_ID_raw)
    subj_type = str(subj_type_raw)

    ##Select valid trials and label them s1, s1dim, s2, s2dim, s3, s3dim (s80 trials excluded (practice trials))
    sel_events, trial_log, n_selected = build_dim_events(eeg_f, min_flash=1, exclude_window=(-0.5, 4.9), response_window=None,
                                        epoch_window=(time_range[0], time_range[1]), n_last_blocks=5)
    trial_log.to_csv(os.path.join(output_folder, f'trial_log_{subj_ID}.csv'), index=False)

    present = {k: v for k, v in EVENT_ID_6.items() if n_selected[k] > 0}
    missing = [k for k in EVENT_ID_6 if k not in present]
    if missing:
        print(f"[WARN] {subj_ID}: no valid trials for {missing}")
    if not present:
        print(f"[SKIP] {subj_ID}: no valid task trials found")
        return None

    ##Epoch all 6 types together (-0.2 to 4.9 s, baseline -0.2 to 0 s)
    ##min_good_per_event=0 so epoch_data never rejects the subject; the minimum is checked below for s1/s2/s3 only
    epochs_full, drop_count, epoch_count_before_drop, good_per_event, _ = epoch_data(
        eeg_f, sel_events, present, None, list(present),
        resampling_freq, time_range, baseline_var, baseline_mode, 
        iti_duration,iti_baseline_duration,threshold,
        SNR_bool=False, convert=convert, min_good_per_event=0,
        raw_reject=eeg_clean)
    del eeg_clean

    too_few = {t: good_per_event.get(t, 0) for t in ['s1', 's2', 's3']
               if good_per_event.get(t, 0) < MIN_GOOD_PER_TYPE}
    if too_few:
        print(f"[SKIP] {subj_ID}: fewer than {MIN_GOOD_PER_TYPE} good epochs for {too_few}. good_per_event={good_per_event}")
        return None

    # ------------------------------------------------
    # Per-type counts: valid trials found vs good epochs saved in the fif
    # ------------------------------------------------
    epoch_counts = {}
    for t in TRIAL_TYPES:
        ##Counted from the event codes (epochs_full[t] would copy the epochs of that type)
        n_saved = int((epochs_full.events[:, 2] == epochs_full.event_id[t]).sum()) if t in epochs_full.event_id else 0
        epoch_counts[f'selected_{t}'] = n_selected[t]
        epoch_counts[f'saved_{t}'] = n_saved
        epoch_counts[f'dropped_{t}'] = n_selected[t] - n_saved
        print(f"{t}: {n_selected[t]} valid trials -> {n_saved} saved")

    epoch_count_before_drop = sum(n_selected.values())
    drop_count = epoch_count_before_drop - len(epochs_full)
    good_ratio = 1 - (drop_count / epoch_count_before_drop) if epoch_count_before_drop else 0

    qual = quality_dict_create(
        subj_ID,
        subj_type,
        bad_channels,
        epoch_count_before_drop,
        drop_count,
        good_ratio,
        epoch_counts=epoch_counts
    )

    ##############saving metadata for the button press and mscls, can be discarded specific false alarms if needed during th eanalysis
    ##Attached before the PCA column is added (epochs have no metadata before this call)
    attach_metadata(epochs_full, trial_log)

    ##PCA: how much of the recording was corrected, and which saved epochs contain a corrected stretch
    ##PCA_STATS is filled by preprocess_raw_eeg in this same worker process, for this subject
    pca_wins = PCA_STATS.get('windows', [])
    onsets = (epochs_full.events[:, 0] - eeg_f.first_samp) / eeg_f.info['sfreq']
    pca_hit = np.array([any(s < o + time_range[1] and e > o + time_range[0] for s, e in pca_wins)
                        for o in onsets], dtype=bool)
    md = epochs_full.metadata.copy()
    md['pca_corrected'] = pca_hit
    epochs_full.metadata = md
    qual.update(
        pca_n_windows=PCA_STATS.get('n_windows', 0),
        pca_seconds=round(PCA_STATS.get('seconds', 0.0), 1),
        pca_percent_recording=round(PCA_STATS.get('percent', 0.0), 2),
        pca_epochs_affected=int(pca_hit.sum()),
        pca_percent_epochs=round(100 * pca_hit.mean(), 1) if len(pca_hit) else 0.0)
    print(f"PCA touched {pca_hit.sum()} of {len(pca_hit)} saved epochs")

    # ------------------------------------------------
    # Save all 6 types in one fif
    # ------------------------------------------------
    epoch_save(
        eeg_f,
        epochs_full,
        fif_dir,
        subj_ID,
        subj_type,
        None,
        "ALL"
    )

    data_quality_error(
        bad_channels=bad_channels,
        epoch_count=epoch_count_before_drop,
        good_count=(epoch_count_before_drop - drop_count)
    )
    return qual


if __name__ == '__main__': ##Worker processes import this file; only the main process runs the part below
    os.makedirs(fif_dir, exist_ok=True) ##Create fif folder if it does not exist
    os.makedirs(output_folder, exist_ok=True) ##Create output folder if it does not exist

    ##Initialize data structures
    process_times = {} ##Dictionary to store processing times
    qual_dict = {} ##Dictionary to store quality information for each subject

    ################# Load and preprocess EEG data ################S#######

    ##Determine whether to pre-process files or just load fif files
    ##Set variable for response loop
    fif_ans = 0

    while fif_ans == 0: ##Loop until a valid response is given
        ##Input on the following question tells it to process raw files *or* skip to importing fif files
        ##FIF_ANSWER=0 or 1 answers without asking (unattended runs)
        fif_var = os.environ.pop('FIF_ANSWER', None) or input('\nDo you already have the fif files saved out for these patients? Please return only the number 0 for no or the number 1 for yes.\n')

        try:
            fif_var = int(fif_var)
        except:
            print('\nYour response was not an integer number.\n')

        if fif_var == 0:
            print('\nThank you for responding no.\n')
            fif_ans = 1
        elif fif_var == 1:
            print('\nThank you for responding yes.\n')
            fif_ans = 1
        else:
            print('\nPlease provide one of the two acceptable answers.\n')

    ##Core loop for processing EEG data
    start_time = time.perf_counter() ##Start timer for processing

    if fif_var == 0: ##If no fif files exist, process the raw data files

        ###Import patient files
        vhdr_files, subj_IDs, subj_types = file_check(data_folder, bad_names) ##Checks files to ensure they are valid files with .vhdr files and containing CASBA stimuli (Excludes EOEC)
        print(vhdr_files) ##Print out the list of valid files

        jobs = group_subject_files(vhdr_files, subj_IDs, subj_types)
        data_bytes = [sum(recording_float64_bytes(f) for f in job['files']) for job in jobs]
        failed = []
        n_done = [0]

        def on_done(i, result, seconds):
            subj_ID = jobs[i]['subj_ID']
            process_times[subj_ID] = seconds
            n_done[0] += 1
            print(f"\n{'=' * 30} [{n_done[0]}/{len(jobs)}] {subj_ID} ({seconds:.0f} s) {'=' * 30}")
            if isinstance(result, Exception): ##Raised outside process_subject's own error handling
                print(f"[ERROR] {subj_ID}: {result!r}")
                failed.append(subj_ID)
                return
            print(result['log'], end='')
            if result['error']:
                failed.append(subj_ID)
            sys.stdout.flush()

        max_workers = MAX_WORKERS or (int(os.environ['FIF_MAX_WORKERS']) if os.environ.get('FIF_MAX_WORKERS') else None)
        ##The worker is taken from this file imported by name, so worker processes find it also when the script
        ##runs inside Spyder/IPython (where functions of __main__ cannot be sent to other processes)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        worker = importlib.import_module(os.path.splitext(os.path.basename(__file__))[0]).process_subject
        ##Jobs with the same subject ID write the same trial log, so they run one after the other, in list order
        results = run_memory_aware(worker, jobs, data_bytes, keys=[str(job['subj_ID']) for job in jobs],
                                   max_workers=max_workers, on_done=on_done)

        ##Quality entries in list order (a later file of the same subject ID replaces an earlier one, as before)
        for job, result in zip(jobs, results):
            if isinstance(result, dict) and result['qual'] is not None:
                qual_dict[str(job['subj_ID'])] = result['qual']

        if failed:
            print(f"\n[ERROR] {len(failed)} subject(s) failed: {failed}")

        # ##Save out quality dictionary
        if qual_dict:
            qual_path = os.path.join(output_folder, 'quality_dict.json')
            qual_backup = os.path.join(output_folder, 'quality_dict_backup.json')
            with open(qual_path, 'w') as f:
                json.dump(qual_dict, f)

    end_time = time.perf_counter() ##End timer for processing
    print(f"\nTotal processing time: {end_time - start_time:.0f} s")
