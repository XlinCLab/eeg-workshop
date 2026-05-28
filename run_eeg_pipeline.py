from mne_bids import read_raw_bids, BIDSPath
from pathlib import Path
from src.preproc import preproc
from src.epoch import create_epochs
from src.average import create_ss_avg, create_grand_average
import matplotlib.pyplot as plt

##### PARAMETERS #####

# Montage
montage = "standard_1020"

# Electrode types
# NB: if not otherwise specified, all electrodes will be set as EEG by default, therefore we designate which electrodes are EOG here
# eog = ["EOGli", "EOGre", "EOGob", "EOGun"]
mastoids = ["ReRef"]

# Filter settings
filter_settings = {"l_freq": 0.1,
                   "h_freq": 30}

# Bad electrodes
# options: None, list of electrodes to mark manually or "Ransac" to detect automatically
bads = "Ransac"

# ICA settings
ica = "eog"  # NB: assumes there are EOG channels in order to compute correlation between them and detected events in order to identify eye-based signals

# Epoching and rejection settings
epoch_times = {"tmin": -0.2,
               "tmax": 1}

reject = {"eeg": 150e-6,
          "eog": 250e-6}

# don't reject based on EOG after ICA correction
# reason is that ICA corrects EOG-related activity but only does so for EEG electrodes
reject_after_ica = {"eeg": 150e-6}

baseline = None

# Event IDs
conditions = {"ANT": 116,
              "REL": 126,
              "NON": 136}

# Electrodes for plotting
plot_picks = ["F7", "F3", "Fz", "F4", "F8", "C3", "Cz", "C4", "P7", "P3", "Pz", "P4", "P8"]

# Task
task = "langproc"

##### FILE PATHS #####

# Paths
DATA_PATH = Path("data")
RAW_PATH = DATA_PATH / "raw_bids"
PROCESSED_PATH = DATA_PATH / "processed"
EPOCHS_PATH = DATA_PATH / "epochs"
DIAGNOSTICS_PATH = DATA_PATH / "diagnostics"
AV_PATH = DATA_PATH / "evokeds"
GRAND_PATH = DATA_PATH / "grand_avs"
PLOT_PATH = Path("outputs/plots")

# List of BIDS input directories
# raw_files = [r for r in RAW_PATH.glob("*.vhdr")]
bids_dirs = [d for d in RAW_PATH.glob("sub-*")]

##### READ RAW FILES AND RUN PREPROCESSING PIPELINE #####

for b in bids_dirs:

    # Extract subject ID
    subj_ID = b.stem.split("-")[1]
    print(f"processing {subj_ID}")

    # Compose BIDS Path
    bids_path = BIDSPath(subject = subj_ID, task = task,
                         root = b.parent)

    # read raw file
    raw = read_raw_bids(bids_path = bids_path,  extra_params = {'preload': True})

    # preprocess and save processed file
    processed = preproc(raw, subj = subj_ID, reref = "old_BV", mastoid_chans = mastoids, bads = bads,
                        ica = ica, ica_dir = DIAGNOSTICS_PATH / "ica",
                        l_freq = filter_settings["l_freq"], h_freq = filter_settings["h_freq"])
    processed.save(PROCESSED_PATH / (subj_ID + "_raw.fif.gz"), overwrite = True)

    # epoch data and save epochs
    epochs = create_epochs(processed, subj_ID, tmin = epoch_times['tmin'], tmax = epoch_times['tmax'],
                           event_id = conditions, baseline = baseline, reject = reject_after_ica,
                           diagnostics_dir = DIAGNOSTICS_PATH / "epochs_dropped",
                           preproc_suffix = ica)
    epochs.save(EPOCHS_PATH / (subj_ID + "_epo.fif.gz"), overwrite = True)

    # create single subject averages
    erps = create_ss_avg(epochs, subj_ID, conditions, AV_PATH, plot=True, 
                         plot_path = DIAGNOSTICS_PATH / "ss_avg_plots")
    
# create grand averages
grand_avs = create_grand_average(AV_PATH, GRAND_PATH, conditions, plot=True, 
                                     plot_path = PLOT_PATH, plot_picks = plot_picks)

plt.close('all')
