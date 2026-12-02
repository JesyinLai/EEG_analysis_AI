##eeg_plotter.py
##Description: A file to plot EEG in set windows to allow for easy data visualization
"""
Plot EEG traces from BrainVision data using MNE.

This script:
- Loads BrainVision EEG data (.vhdr, .eeg, .vmrk)
- Allows the user to define a time window to plot
- Allows the user to select specific channels or plot all channels by default
- Produces a time-series plot of the EEG data

Requirements:
- mne
- matplotlib
"""

import mne
import matplotlib.pyplot as plt
import numpy as np
from core.utils_v6 import mark_breaks_as_bad

# =========================
# USER-DEFINED PARAMETERS
# =========================

# Path to the BrainVision header file (.vhdr)
vhdr_path = r"C:\Vistim\casba-ds3-hoenn\HITLAB_07242025\120-018\120_018_2025-08-18_15-19-19.vhdr"

# Time window to plot (in secocondands)
tmin = 0.0     # start time (seconds)
tmax = 1000.0     # end time (seconds)

# Channels to plot
# - Set to None to plot all channels
# - Or provide a list of channel names, e.g. ['Fz', 'Cz', 'Pz']
channels = None
##Bad channels for C26894: ['Fp1', 'Fp2', 'Fz', 'F7', 'T9', 'F10', 'T8', 'F8', 'F4', 'P3', 'F9', 'C3', 'F3', 'P8', 'T10']

# Scale of EEG to be shown
eeg_scale = 50e-6 ##Magnitude of EEG to be shown on plots in volts (e-6 is microVolts)

# Whether to apply average reference before plotting
apply_avg_reference = False

# Filter parameters for plotting pre-processed data
band_freqs = [1, 40]
notch_freqs = [60]

# =========================
# LOAD DATA
# =========================

# Load BrainVision data
raw = mne.io.read_raw_brainvision(
    vhdr_path,
    preload=True,
    verbose=True
)

# Pull events from BrainVision data
events, event_id = mne.events_from_annotations(raw)

# =========================
# OPTIONAL PREPROCESSING
# =========================

if apply_avg_reference:
    raw.set_eeg_reference('average', projection=False)

# =========================
# CHANNEL SELECTION
# =========================

##Data for raw plots
if channels is not None:
    raw_plot = raw.copy().pick_channels(channels)
else:
    raw_plot = raw.copy()

##Pre-processed data for plotting
if channels is not None:
    filt_plot = raw.copy().pick_channels(channels)
else:
    filt_plot = raw.copy()

# =========================
# TIME WINDOW SELECTION
# =========================

# Crop data to the desired time window
raw_plot.crop(tmin=tmin, tmax=tmax)
filt_plot.crop(tmin=tmin, tmax=tmax)

# =========================
# BASIC TRIAL INFORMATION
# =========================

##Print sampling frequency and trial duration
sfreq = raw.info['sfreq']
duration_sec = raw.times[-1]

print(f"Sampling rate: {sfreq:.2f} Hz")
print(f"Total duration: {duration_sec:.2f} seconds")

##Print start points for Resting, Stimulated, and Rotation trials

##Function for pulling specific marker times
def get_marker_times(raw, events, event_id, marker_label):
    ##Return event times (in seconds) for a given BrainVision marker label.
    marker_code = None ##Preset blank code for target event
    
    ##Cycle through events to search for target event
    for id in event_id:
        if marker_label == id:
            marker_code = event_id[id]
    
    ##If not event found, return nothing
    if marker_code == None:
        return []

    samples = events[events[:, 2] == marker_code][:, 0]
    return samples / raw.info['sfreq']

##Pull start times for Resting, Stimulated, and Rotation trials
s2000_times = get_marker_times(raw, events, event_id, 'Stimulus/s2000') ##Resting start
s1001_times = get_marker_times(raw, events, event_id, 'Stimulus/s1001') ##Resting end
s80_times = get_marker_times(raw, events, event_id, 'Stimulus/s80') ##Block starts
s90_times = get_marker_times(raw, events, event_id, 'Stimulus/s90') ##Block ends

##Report the start times for each trial type
print("\nEvent timing summary:")

if s2000_times:
    print(f"Resting state start (s2000): {s2000_times[0]:.2f} s")
else:
    print("Resting state start (s2000): NOT FOUND")

if s1001_times:
    print(f"Resting state end (s1001): {s1001_times[0]:.2f} s\n")
else:
    print("Resting state end (s1001): NOT FOUND\n")

if len(s80_times) >= 1:
    print(f"Stimulation start (first s80): {s80_times[0]:.2f} s")
else:
    print("Stimulation start (first s80): NOT FOUND")

if len(s90_times) >= 4:
    print(f"Stimulation end (fifth s90): {s90_times[4]:.2f} s\n")
else:
    print("Stimulation end (fifth s90): NOT FOUND\n")

if len(s80_times) >= 6:
    print(f"Rotation start (sixth s80): {s80_times[5]:.2f} s")
else:
    print("Rotation start (sixth s80): NOT FOUND")

if len(s90_times) >= 8:
    print(f"Rotation end (ninth s90): {s90_times[8]:.2f} s\n")
else:
    print("Rotation end (ninth s90): NOT FOUND\n")

# =========================
# PLOTTING RAW DATA
# =========================

# Plot EEG traces
raw_plot.plot(
    start=0.0,                   # start at beginning of cropped data
    duration=(tmax - tmin),      # duration of plot
    scalings=dict(eeg=eeg_scale),
    n_channels=len(raw_plot.ch_names),
    title="Raw EEG Traces",
    show=True,
    block=True
)

# =========================
# PREPROCESSING
# =========================

##Notch filtering
sfreq = filt_plot.info["sfreq"]
nyq = sfreq / 2.0
freqs = np.arange(notch_freqs[0], nyq, notch_freqs[0])
for f in freqs:
    filt_plot.notch_filter(
        freqs=[f],  # one at a time
        method="iir",
        iir_params=dict(order=4, ftype="butter"),
        phase="zero",
        verbose=False,
    )

##Bandpass filtering
filt_plot.filter(
    l_freq=band_freqs[0],
    h_freq=band_freqs[1],
    method="iir",
    iir_params=dict(order=4, ftype="butter"),
    phase="zero",
    verbose=False,
)

##Resampling
filt_plot, events_f = filt_plot.resample(
    256, npad="auto", verbose=False, events=events
)

##Mark breaks as bad (Not strictly necessary, but keeping consistent with product pipeline)
raw_processed = mark_breaks_as_bad(filt_plot)



# =========================
# PLOTTING PRE-PROCESSED DATA (UP TO BAD CHANNEL DETECTION)
# =========================

# Plot EEG traces
filt_plot.plot(
    start=0.0,                   # start at beginning of cropped data
    duration=(tmax - tmin),      # duration of plot
    scalings=dict(eeg=eeg_scale),
    n_channels=len(filt_plot.ch_names),
    title="EEG Traces",
    show=True,
    block=True
)

# =========================
# OPTIONAL: STATIC MATPLOTLIB EXPORT
# =========================
# Uncomment below if you want a static matplotlib figure instead
#
# data, times = raw_plot.get_data(return_times=True)
# plt.figure(figsize=(12, 8))
#
# for i, ch_name in enumerate(raw_plot.ch_names):
#     plt.plot(times, data[i] + i * 10e-6, label=ch_name)
#
# plt.xlabel("Time (s)")
# plt.ylabel("Amplitude (offset per channel)")
# plt.title("EEG Traces")
# plt.yticks([])
# plt.show()