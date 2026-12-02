##stim_plots.py
##A script to create plots of grand average EEG data for Vistim stimuli
##Date: 03/04/2025

###Import necessary packages
import mne
from mne import io, Epochs
from mne.preprocessing import ICA
import numpy as np
import chardet
import os
import matplotlib.pyplot as plt
import pandas as pd
import json
import pickle

##Pull in Anya functions
from core.utils_v10 import *

###Define paths and initial variables
#data_folder = '.\\data_cnt' ##Folder for raw data files
baseline_mode='combined_pre_post_0.5' 
fif_dir = '.\\data_fif\\'+baseline_mode ##Folder for fif files
output_folder = '.\\output\\grand_averages_'+baseline_mode ##Folder for output files
os.makedirs(output_folder, exist_ok=True) ##Create output folder if it does not exist
mon_path = ".\\standard_1020_24ch.elc" ##Path to montage file for EEG cap

figfolder = os.path.join(output_folder) ##Folder for SSVEP figures
os.makedirs(figfolder, exist_ok=True)

##EEG analysis variables
erps = ['s1', 's2', 's3'] #['Stimulus/s1', 'Stimulus/s2', 'Stimulus/s3']
resampling_freq = 256 ##Resampling frequency
time_range = [0, 5.0] #Total trial length in [tmin, tmax] format and seconds
evoked_range = [0, 5.0] #Total trial length in [tmin, tmax] format and seconds
band_freqs = [1, 40] ##Bandpass filter values
notch_freqs = [60,50] ##Notch filter values
baseline = 0.5 ##Baseline window

baseline_var = None ##Baseline correction: -200 to 0 ms

iti_duration=0.5
iti_baseline_duration=0.2 # the last x sec of each ITI

amp=[-2.5,2.5]
threshold = 200e-6 ##Threshold voltage for artifacts
SNR_bool = False ##Perform SNR check for excluding data
eog_ch = ['Fp1']
# ssvep_range = [1.4, 4.4] #Time range of interest for SSVEP analysis (Seconds)
# ssvep_freq = 10 ##Frequency of SSVEP signal

##SNR vars
# neighbors = 3 ##Number of nearby frequencies to compare to for SNR in frequency
# skips = 2 ##Number of nearby frequencies to skip before comparing for SNR in frequency
# target_freqs = [9, 11]
# SNR_thresh = 4
# n_fft = 512 ##Number of FFT bins

##Channels for analysis; EOG and SSVEP channels set
#ssvep_chs = ['5RC', '5LC']
#ssvep_pairs = [['5RC','5LC'],['9R','9L']]



# ##Lists of relevant patients for different conditions
# ##Patients by diagnosis type
# AD_list = ['A026_FU', 'A039', 'A070', 'A017', 'A074', 'A052', 'A073', 'ANUK005', 'A061', 'A029', 'A026', 'A056', 'A050', 'A005', 'A080', 'ANUK006', 'A057', 'A040', 'A010']
# MCI_list = ['A034', 'ANUK003', 'A032', 'A072', 'A071', 'ANUK004', 'A009', 'A078', 'A037', 'A043']
# SCD_list = ['A018', 'A027', 'A079', 'A021', 'A051', 'A038', 'A002', 'A001', 'A023', 'A069', 'A019_FU', 'A035', 'A022', 'A025_FU', 'A055', 'A019', 'A024', 'A031', 'A028', 'A046', 'A022_FU', 'A049', 'A025', 'A062', 'A031_FU', 'A045', 'A077', 'A020', 'A030', 'A021_FU']

# ##Top 10 patients in terms of SNR for AD And SCD
# AD_best_list = ['A026', 'A026_FU', 'A039', 'A040', 'ANUK006', 'A017', 'A057', 'ANUK005', 'A074', 'A052']
# SCD_best_list = ['A023', 'A051', 'A035', 'A038', 'A062', 'A031_FU', 'A018', 'A031', 'A025_FU', 'A049']

# ##Patients by amyloid ranges (three even splits of 16)
# ##amy_low = 0.91 - 1.05
# amy_low = ['A032','A049','A068','A028','A034','A018','A027','A055','A046','A035','A038','A024','A053', 'A069', 'A062', 'A022']
# ##amy_mid = 1.05 - 1.59
# amy_mid = ['A045','A023','A025','A071','A051','A061','ANUK006','A020','A040','A029','ANUK005','A019','A031','ANUK004','A017','A026']
# ##amy_high = 1.6 - 1.82
# amy_high = ['ANUK003','A050','A021','A005','A010','A052','A070','A043','A056','A037','A072','A009','A073','A039','A030','A057']


##Strings to explicitly exclude from the list of data directories to consider
bad_names = ["CBSPSY", "place"]

##Preallocate variables
empty_epochs = {} ##Empty epochs for each subject go here
evoked_dict = {} ##Evoked averages for each subject and stimulus go here
evoked_dict[baseline_mode]={}
# evoked_dict['AD'] = {} ##Creating keys for each patient group
# evoked_dict['MCI'] = {}
# evoked_dict['SCD'] = {}

# ##Import data quality dictionary
# qual_path = os.path.join(output_folder, 'quality_dict.json')

# with open(qual_path, 'r') as f:
    # qual_dict = json.load(f)

###Import patient epoch files
fif_files, subj_IDs, subj_types = fif_check(fif_dir, bad_names) ##Checks directory for fif files    

for fif_index in range(0, len(fif_files)):
    if 'epo' in fif_files[fif_index]:
        grand_epochs=[]
        grand_epochs = mne.read_epochs(fif_files[fif_index], preload = True) ##Load in fif files

        subj_ID = subj_IDs[fif_index]
        subj_type = subj_types[fif_index]
        empty_epochs[subj_ID] = []
    
        if subj_type == "Standard":
            subj_label = subj_ID
        else:
            subj_label = str(subj_ID + '_' + subj_type)
    
        print(grand_epochs.event_id.keys())
    
        #old_keys = list(grand_epochs.event_id.keys())
        
        # if len(old_keys) != 4:
        #     print(f"Skipping {subj_ID}: expected 4 event types, found {len(old_keys)} -> {old_keys}")
        #     continue
        
        #grand_epochs.event_id = dict(zip(erps, [grand_epochs.event_id[k] for k in old_keys]))
    
        for erp in erps:
            evoked = grand_epochs[erp].average() ##Create evoked object for each stimulus
            evoked.crop(tmin = evoked_range[0], tmax = evoked_range[1]) ##Crop to window defined in evoked_range
            erp_name = erp
            
            found_group = True
            try:
                evoked_dict[baseline_mode][erp_name].append(evoked)
            except KeyError:
                evoked_dict[baseline_mode][erp_name] = [evoked]
    
            ##This is where the patient data is split into separate dictionaries based on the diagnosis type or amyloid level
            # ## Diagnosis groups
            # if subj_ID in pos_best_list: ##If subject is in the A+N+ group
            #     found_group = True
            #     try:
            #         evoked_dict['A+N+'][erp_name].append(evoked)
            #     except KeyError:
            #         evoked_dict['A+N+'][erp_name] = [evoked]
            
            # if subj_ID in neg_best_list: ##If subject is in the A-N- group
            #     found_group = True
            #     try:
            #         evoked_dict['A-N-'][erp_name].append(evoked)
            #     except KeyError:
            #         evoked_dict['A-N-'][erp_name] = [evoked]
            
            # ## Amyloid groups
            # if subj_ID in amy_high: ##If subject is in the amy_high group
            #     found_group = True
            #     try:
            #         evoked_dict['amy_high'][erp_name].append(evoked)
            #     except KeyError:
            #         evoked_dict['amy_high'][erp_name] = [evoked]
            
            # if subj_ID in amy_mid: ##If subject is in the amy_mid group
            #     found_group = True
            #     try:
            #         evoked_dict['amy_mid'][erp_name].append(evoked)
            #     except KeyError:
            #         evoked_dict['amy_mid'][erp_name] = [evoked]
            
            # if subj_ID in amy_low: ##If subject is in the amy_low group
            #     found_group = True
            #     try:
            #         evoked_dict['amy_low'][erp_name].append(evoked)
            #     except KeyError:
            #         evoked_dict['amy_low'][erp_name] = [evoked]
            
            if not found_group:
                print(f'\nThe subject ID {subj_ID} was not found in any patient group.\n')
                
                
s1_ga = mne.grand_average(evoked_dict[baseline_mode]['s1'])
s2_ga = mne.grand_average(evoked_dict[baseline_mode]['s2'])
s3_ga = mne.grand_average(evoked_dict[baseline_mode]['s3'])

# Plot grand averages for O1 and O2 only
fig = s1_ga.plot(
    picks=['O1', 'O2'],
    spatial_colors=True,
    titles=dict(eeg="s1 Grand Average (O1, O2)"),
    window_title="s1 Grand Average",
    ylim=dict(eeg=[amp[0], amp[1]])
)
fig.savefig(os.path.join(figfolder, "s1_O1_O2.png"))

fig = s2_ga.plot(
    picks=['O1', 'O2'],
    spatial_colors=True,
    titles=dict(eeg="s2 Grand Average (O1, O2)"),
    window_title="s2 Grand Average",
    ylim=dict(eeg=[amp[0], amp[1]])
)
fig.savefig(os.path.join(figfolder, "s2_O1_O2.png"))

fig = s3_ga.plot(
    picks=['O1', 'O2'],
    spatial_colors=True,
    titles=dict(eeg="s3 Grand Average (O1, O2)"),
    window_title="s3 Grand Average",
    ylim=dict(eeg=[amp[0], amp[1]])
)
fig.savefig(os.path.join(figfolder, "s3_O1_O2.png"))
