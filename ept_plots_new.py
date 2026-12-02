##ept_plots_new.py
##Plot the primary power bands, grand average evoked potential, and Posterior Dominant Rhythm (PDR) associated with the EPT task
##Author: Joe Rexwinkle
##Date: 04/27/2025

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

##Pull in necessary functions
from core.utils_v10 import *

###Define paths and initial variables
data_folder = str(input('\nWhat directory are the patient files stored in? Please enter the full path to the folder without additional notation (e.g., quotation marks).\n'))
output_folder = f'{data_folder}\\output'
os.makedirs(output_folder, exist_ok=True)
fif_dir = f'{data_folder}\\fif'
os.makedirs(fif_dir, exist_ok=True)
mon_path = 'standard_1020_24ch.elc' ##Path to montage file for EEG data

##EEG analysis variables
erps = ['Stimulus/s1', 'Stimulus/s2', 'Stimulus/s3']
resampling_freq = 250 ##Resampling frequency
time_range = [0, 4.4] #Total trial length in [tmin, tmax] format and seconds
evoked_range = [0, 4.4] #Total trial length in [tmin, tmax] format and seconds
band_freqs = [1, 30] ##Bandpass filter values
notch_freqs = [60] ##Notch filter values
evoked_range = [0, 0.5] ##Length of window to plot for grand averages in [tmin, tmax] format and seconds
baseline = 0.5 ##Baseline correction time range in seconds
threshold = 200e-6 ##Threshold for bad channels in volts
SNR_bool = False ##Boolean for SNR calculation
n_fft = 500 ##Number of FFT bins
# ssvep_range = [1.4, 4.4] #Time range of interest for SSVEP analysis (Seconds)
# ssvep_freq = 10 ##Frequency of SSVEP signal

##Power bands of interest
delta_range = [1, 4] #Theta band range in Hz
theta_range = [4, 8] #Theta band range in Hz
alpha_range = [8, 12] #Alpha band range in Hz
beta_range = [12, 30] #Beta band range in Hz

##SNR vars
# neighbors = 3 ##Number of nearby frequencies to compare to for SNR in frequency
# skips = 2 ##Number of nearby frequencies to skip before comparing for SNR in frequency
# target_freqs = [9, 11]
# SNR_thresh = 4
# n_fft = 512 ##Number of FFT bins

##Channels for analysis; EOG and SSVEP channels set
#ssvep_chs = ['5RC', '5LC']
#ssvep_pairs = [['5RC','5LC'],['9R','9L']]
eog_ch = ['Fp1'] ##Channel used to filter blinks with ICA
PDR_ch = ['O1'] ##Channel for PDR analysis
occ_ch = ['O1', 'O2'] ##Occipital channels for PDR analysis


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
# evoked_dict['AD'] = {} ##Creating keys for each patient group
# evoked_dict['MCI'] = {}
# evoked_dict['SCD'] = {}

# ##Import data quality dictionary
# qual_path = os.path.join(output_folder, 'quality_dict.json')

# with open(qual_path, 'r') as f:
    # qual_dict = json.load(f)

##Set variable for response loop
fif_ans = 0

while fif_ans == 0: ##Loop until a valid response is given
    ##Input on the following question tells it to process raw files *or* skip to importing fif files
    fif_var = input('\nDo you already have the fif files saved out for these patients? Please return only the number 0 for no or the number 1 for yes.\n')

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

##If data is not yet stored in fif files, create them
if fif_var == 0:

    ###Import patient files
    vhdr_files, subj_ID, subj_type = file_check_single(data_folder) ##Checks files to ensure they are valid files with .vhdr files and containing CASBA stimuli (Excludes EOEC)    

    for vhdr_index in range(0, len(vhdr_files)):
        
        ##Load in the vhdr file and create a raw object
        raw, events, event_id = import_eeg(vhdr_files[vhdr_index], mon_path)

        ##Pre-process EEG data
        eeg_f, events_f, bad_channels = preprocess_raw_eeg(raw = raw, l_freq = band_freqs[0], h_freq = band_freqs[1], notch_freq = notch_freqs, resampling_freq = resampling_freq, events = events, erps = erps, eog_ch = eog_ch, plot = 0)

        ##Calculate grand epochs for each subject and stimulus
        grand_epochs, drop_count = epoch_data(eeg_f, events_f, event_id, None, erps, time_range, baseline, threshold, SNR_bool)

        ##Save out epochs to fif files
        epoch_save(eeg_f, grand_epochs, fif_dir, subj_ID, subj_type, None)

###Import patient epoch files
fif_files, subj_IDs, subj_types = fif_check(fif_dir, bad_names) ##Checks directory for fif files    

for fif_index in range(0, len(fif_files)):
    if 'eeg' in fif_files[fif_index]:
        raw = mne.io.read_raw(fif_files[fif_index], preload = True) ##Load in raw files
        raw_duration_minute = round(raw.duration/60) ##Convert duration to minutes
        raw_duration_second = round(raw.duration%60) ##Convert duration to seconds
        
        raw_eventless = raw.copy() ##Create a copy of the raw object without events
        raw_eventless.set_annotations(None) ##Set the annotations to None to remove events from the plot
        # events_blank = np.column_stack((np.arange(0, raw.duration, raw.duration), np.zeros(1, dtype=int), np.array([0]))) ##Create blank events for the plot
        # axes = plt.subplot()
        fig = raw_eventless.plot(duration = raw_eventless.duration, 
                                title = str(f'EEG During {raw_duration_minute} Minute and {raw_duration_second} Second Session'), 
                                n_channels = 24, show_scrollbars = False, show_scalebars = False,
                                show = False, block = True) ##Plot raw files for EPT report
        # fig.axes[0].set_title(f'EEG During {raw_duration_minute} Minute EPT Session', fontsize=20) ##Set title of the plot
        fig.suptitle(f'EEG During {raw_duration_minute} Minute and {raw_duration_second} Second Session', fontsize=12) ##Set title of the plot
        fig.subplots_adjust(top=0.9) ##Adjust the plot to fit the title
        plt.show()

        # raw_data, raw_times = raw.get_data(return_times = True)
        # fig.show()
        fig.savefig(f'{output_folder}\\EEG_{subj_IDs[fif_index]}.png', dpi=300) ##Save the plot to the output folder

    # if 'epo' in fif_files[fif_index]:
    #     grand_epochs = mne.read_epochs(fif_files[fif_index], preload = True) ##Load in fif files

    #     subj_ID = subj_IDs[fif_index]
    #     subj_type = subj_types[fif_index]
    #     empty_epochs[subj_ID] = []

    #     # print(grand_epochs.event_id)

    #     countvar = 0 ##Set counter
    #     for event_key in grand_epochs.event_id.keys():
    #         countvar += 1 ##Increment counter
    #         if countvar == 1:
    #             grand_epochs.event_id['Stimulus/s1'] = grand_epochs.event_id.pop(event_key)
    #         elif countvar == 2:
    #             grand_epochs.event_id['Stimulus/s2'] = grand_epochs.event_id.pop(event_key)
    #         elif countvar == 3:
    #             grand_epochs.event_id['Stimulus/s3'] = grand_epochs.event_id.pop(event_key)

    #     print(grand_epochs.event_id)

    #     for erp in erps:
    #         evoked = grand_epochs[erp].average() ##Create evoked object for each stimulus
    #         evoked.crop(tmin = evoked_range[0], tmax = evoked_range[1]) ##Crop to window defined in evoked_range
    #         erp_name = erp.replace('Stimulus/','')

    #         if erp_name not in evoked_dict.keys(): ##If the key does not exist, create it
    #             evoked_dict[erp_name] = [] ##Create a new list for the key
            
    #         evoked_dict[erp_name].append(evoked)

##########################Grand Average Evoked Potential##########################
# ##Create grand averages for each condition and stimulus
# S1_ga = mne.grand_average(evoked_dict['s1'])
# S2_ga = mne.grand_average(evoked_dict['s2'])
# S3_ga = mne.grand_average(evoked_dict['s3'])

# ##Plot grand averages for each condition and stimulus
# ##"titles" is the title of the plot, "window_title" is the title of the window, and "ylim" is the y-axis limits
# fig = S1_ga.plot(picks = 'eeg', titles = dict(eeg = "S1 Grand Average"), window_title = "S1 Grand Average", ylim=dict(eeg=[-4.0, 4.0]))
# fig.savefig(f'{output_folder}\\Grand_Average_S1.png', dpi=300)

# fig = S2_ga.plot(picks = 'eeg', titles = dict(eeg = "S2 Grand Average"), window_title = "S2 Grand Average", ylim=dict(eeg=[-4.0, 4.0]))
# fig.savefig(f'{output_folder}\\Grand_Average_S2.png', dpi=300)

# fig = S3_ga.plot(picks = 'eeg', titles = dict(eeg = "S3 Grand Average"), window_title = "S3 Grand Average", ylim=dict(eeg=[-4.0, 4.0]))
# fig.savefig(f'{output_folder}\\Grand_Average_S3.png', dpi=300)
################################################################################

##########################Power Bands##########################
# ##Generate plots of the power bands
# ##Calculate the power spectral density (PSD) for EPT data
# raw_psd = grand_epochs.compute_psd(method = 'welch', 
#                                         n_fft = n_fft, 
#                                         n_overlap = 0, 
#                                         n_per_seg = None,
#                                         tmin = time_range[0], 
#                                         tmax = time_range[1],
#                                         fmin = band_freqs[0], 
#                                         fmax = band_freqs[1],
#                                         window = 'boxcar',
#                                         verbose = False, 
#                                         picks = None, 
#                                         exclude = 'bads',
#                                         )

# ##Extract the data and frequencies from the PSD object
# psd, freqs  = raw_psd.get_data(return_freqs = True) ##psd is a 3D array with shape (n_epochs, n_channels, n_freqs), freqs is a 1D array with shape (n_freqs,)
# print(psd.shape) ##Print the shape of the PSD data to check the dimensions

# ##Pull indices for power bands of interest and average the power in each band
# delta_ind = [i for i,v in enumerate(freqs) if v > delta_range[0] and v < delta_range[1]] ##Find the index of the delta band in the frequency array
# delta_power = psd[:, :, delta_ind].mean() ##Calculate the mean power in the delta band across channels

# theta_ind = [i for i,v in enumerate(freqs) if v > theta_range[0] and v < theta_range[1]] ##Find the index of the theta band in the frequency array
# theta_power = psd[:, :, theta_ind].mean() ##Calculate the mean power in the theta band across channels

# alpha_ind = [i for i,v in enumerate(freqs) if v > alpha_range[0] and v < alpha_range[1]] ##Find the index of the alpha band in the frequency array
# alpha_power = psd[:, :, alpha_ind].mean() ##Calculate the mean power in the alpha band across channels

# beta_ind = [i for i,v in enumerate(freqs) if v > beta_range[0] and v < beta_range[1]] ##Find the index of the beta band in the frequency array
# beta_power = psd[:, :, beta_ind].mean() ##Calculate the mean power in the beta band across channels

# bands = ['Delta', 'Theta', 'Alpha', 'Beta'] ##Create a list of the bands for the x-axis labels
# band_powers = [delta_power, theta_power, alpha_power, beta_power] ##Create a list of the band powers for the y-axis values

# plt.bar(bands, band_powers, color = ['blue', 'green', 'red', 'purple']) ##Create a bar plot of the band powers
# plt.title('Power Bands during EPT Task')
# plt.xlabel('Frequency Band')
# plt.ylabel('Power (V^2/Hz)')

# plt.savefig(f'{output_folder}\\Power_Bands_EPT.png', dpi=300) ##Save the plot to the output folder
# plt.show() ##Show the plot
###############################################################

##########################Posterior Dominant Rhythm (PDR)##########################
# ##Generate plots of the PDR
# O1_psd = grand_epochs.compute_psd(method = 'welch', 
#                                         n_fft = n_fft, 
#                                         n_overlap = 0, 
#                                         n_per_seg = None,
#                                         tmin = time_range[0], 
#                                         tmax = time_range[1],
#                                         fmin = band_freqs[0], 
#                                         fmax = band_freqs[1],
#                                         window = 'boxcar',
#                                         verbose = False, 
#                                         picks = PDR_ch, 
#                                         exclude = "bads"
#                                         )

# ##Extract the data and frequencies from the PSD object
# psd_PDR, freqs_PDR  = O1_psd.get_data(return_freqs = True)
# print(psd_PDR.shape) ##Print the shape of the PSD data to check the dimensions

# ##Pull alpha power band for each trial
# alpha_ind_PDR = [i for i,v in enumerate(freqs_PDR) if v > alpha_range[0] and v < alpha_range[1]] ##Find the index of the alpha band in the frequency array
# alpha_power_PDR = psd_PDR[:, 0, alpha_ind_PDR] ##Pull the alpha power for each trial
# alpha_freqs_PDR = freqs_PDR[alpha_ind_PDR] ##Pull the frequencies associated with the alpha power for each trial

# ##Pull maximum power frequency for each trial
# max_power = [] ##Preallocate the maximum power variable
# max_freq = [] ##Preallocate the max frequency variable
# max_power_trial = 0 ##Preallocate a variable to store the trial with the maximum alpha power
# max_power_total = 0 ##Preallocate a variable to store the maximum alpha power across trials

# for i in range(0, alpha_power_PDR.shape[0]): ##Loop through each trial
#     max_power.append(np.max(alpha_power_PDR[i, :])) ##Find the maximum power for each trial
#     max_freq.append(alpha_freqs_PDR[np.argmax(alpha_power_PDR[i, :])]) ##Find the frequency associated with the maximum power frequency for each trial
#     if max_power[-1] > max_power_total:
#         max_power_total = max_power[-1]
#         max_power_trial = i

# avg_max_power = np.mean(max_power) ##Calculate the average maximum power across trials
# median_max_freq = np.median(max_freq) ##Calculate the average maximum frequency across trials

# print(f'\nThe Posterior Dominant Rhythm (PDR) is approximately {median_max_freq} Hz with an average power of {avg_max_power} V^2/Hz.\n') ##Print the PDR information

# ##Plot the PDR data across occipital channels (defined as occ_ch)
# alpha_epochs = grand_epochs[max_power_trial].copy().filter(alpha_range[0], alpha_range[1], picks = occ_ch) ##Create a copy of the epochs object with only the occipital channels

# fig = alpha_epochs.plot(picks = occ_ch, 
#                     title = "Posterior Dominant Rhythm (PDR)", 
#                     show = True)

# for x in range(5):  # Add vertical lines at integer seconds from 0 to 4
#     fig.mne.ax_main.axvline(x, color='green', linestyle='--')

# fig.savefig(f'{output_folder}\\PDR_EPT.png', dpi=300) ##Save the plot to the output folder
##################################################################################