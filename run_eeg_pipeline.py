from pathlib import Path

import matplotlib.pyplot as plt
import mne
from mne_bids import read_raw_bids, BIDSPath
import pandas as pd

from src.bids import bids_conversion
from src.preproc import preproc
from src.triggers import evaluate_responses, get_trial_responses, process_triggers
from src.epoch import create_epochs, retrieve_window_avs
from src.average import create_ss_avg, create_grand_average
from src.utils import logger, make_parent_dir

##### OPTIONS #####
# Perform BIDS conversion?
convert_bids = True
# Recompute preprocessing / epoching if file already exists?
compute_from_scratch = False

##### PARAMETERS #####

# Montage
# NB: this variable is not passed anywhere
montage = "standard_1020"

# Electrode types
# NB: if not otherwise specified, all electrodes will be set as EEG by default, therefore we designate which electrodes are EOG here
eog = ["LO1", "LO2", "SO2", "IO2"]
mastoids = ["A1"]

# Filter settings
filter_settings = {"l_freq": 0.1,
                   "h_freq": 30}

# Bad electrodes
# options: None, list of electrodes to mark manually or "Ransac" to detect automatically
bads = "Ransac"

# ICA settings
# options: None, "eog" (for EOG correction only - requires EOG electrodes), "label"
# NB: assumes there are EOG channels in order to compute correlation between them and detected events in order to identify eye-based signals
ica = "eog"

# Epoching and rejection settings
epoch_times = {"tmin": -0.2,
               "tmax": 1}
baseline = None

reject = {"eeg": 150e-6,
          "eog": 250e-6}

# Downsample to 500Hz
downsample = 500

# don't reject based on EOG after ICA correction
# reason is that ICA corrects EOG-related activity but only does so for EEG electrodes
reject_after_ica = {"eeg": 150e-6}

# Critical event IDs
conditions = {
    "MATCH_AGENT_PRONOMEN": 201,
    "MATCH_AGENT_ATTRIBUT": 202,
    "MATCH_AGENT_NOMEN": 203,
    "MISMATCH_AGENT_PRONOMEN": 206,
    "MISMATCH_AGENT_ATTRIBUT": 207,
    "MISMATCH_AGENT_NOMEN": 208,
    "MATCH_PATIENT_PRONOMEN": 211,
    "MATCH_PATIENT_ATTRIBUT": 212,
    "MATCH_PATIENT_NOMEN": 213,
    "MISMATCH_PATIENT_PRONOMEN": 216,
    "MISMATCH_PATIENT_ATTRIBUT": 217,
    "MISMATCH_PATIENT_NOMEN": 218,
    # NB: only codes for pronouns in filler items
    "FILLER_GENDER_PRONOMEN": 241,
    "FILLER_ANIMACY_PRONOMEN": 243,
    "FILLER_PLURAL_PRONOMEN": 245,
}
block_codes = {
    1: 181,
    2: 182,
    3: 183,
    4: 184,
    5: 185,
}
QUESTION_CODE = 195
CORRECT_ANSWER_CODE = 196
INCORRECT_ANSWER_CODE = 197
ANSWER_TIMEOUT_CODE = 199
action_codes = {
    QUESTION_CODE,  # task presented
    CORRECT_ANSWER_CODE,
    INCORRECT_ANSWER_CODE,
    ANSWER_TIMEOUT_CODE,
}
per_subject_responses = {}

# Windows for analysis
# taken from Bornkessel-Schlesewsky et al. (2015) for the sample data
windows = {
        "prestim":(-0.2, 0),
        "n400" : (0.35, 0.5),
        "late_pos": (0.50, 0.8)  # somewhat later than typical because participants in study for sample data were older adults
        }

# Electrodes for plotting
plot_picks = ["F7", "F3", "Fz", "F4", "F8", "C3", "Cz", "C4", "P7", "P3", "Pz", "P4", "P8"]

# Task
task = "langproc"

##### FILE PATHS #####

# Paths
DATA_PATH = Path("trace-data")
RAW_PATH = DATA_PATH / "sourcedata"
BIDS_PATH = DATA_PATH / "raw_bids"
PROCESSED_PATH = DATA_PATH / "processed"
EPOCHS_PATH = DATA_PATH / "epochs"
DIAGNOSTICS_PATH = DATA_PATH / "diagnostics"
WINDOWS_PATH = DATA_PATH / "windows"
AV_PATH = DATA_PATH / "evokeds"
GRAND_PATH = DATA_PATH / "grand_avs"
OUTPUT_PATH = DATA_PATH / "outputs"
PLOT_PATH = OUTPUT_PATH / "plots"
RESPONSES_PATH = OUTPUT_PATH / "responses"

#### CONVERT TO BIDS IF REQUESTED ####

if convert_bids:
    for r in RAW_PATH.glob("*.vhdr"):
        # convert to BIDS and write to BIDS directory
        bids_conversion(r, BIDS_PATH, task = task, eog = eog, mastoids = mastoids)


##### READ BIDS-CONVERTED FILES AND RUN PREPROCESSING PIPELINE #####

for b in BIDS_PATH.glob("sub-*"):

    # Extract subject ID
    subj_ID = b.stem.split("-")[1]
    logger.info(f"Processing participant {subj_ID}")

    # Preprocess and save processed file
    processed_file = PROCESSED_PATH / (subj_ID + "_raw.fif.gz")

    if processed_file.is_file() and (compute_from_scratch is False): # don't recompute if file exists unless requested
        logger.info(f"Skipping preprocessing for participant {subj_ID}: output exists")
        processed = mne.io.read_raw(processed_file, preload = True)
    else:
        # Compose BIDS Path
        bids_path = BIDSPath(subject = subj_ID, task = task,
                         root = b.parent)

        # Read raw file
        raw = read_raw_bids(bids_path = bids_path,  extra_params = {'preload': True})

        # Downsample to default sampling rate (500Hz) if recorded at a higher rate
        logger.info(f"Sampling rate of participant {subj_ID}: {raw.info['sfreq']:g} Hz")
        if raw.info['sfreq'] > downsample:
            logger.info(f"Downsampling participant {subj_ID} from {raw.info['sfreq']:g} Hz to {downsample} Hz")
            raw.resample(sfreq=downsample)

        processed = preproc(raw, 
                            subj = subj_ID, 
                            reref = "old_BV", 
                            mastoid_chans = mastoids, 
                            bads = bads,
                            ica = ica, 
                            ica_dir = DIAGNOSTICS_PATH / "ica",
                            l_freq = filter_settings["l_freq"], 
                            h_freq = filter_settings["h_freq"])
        make_parent_dir(processed_file)
        processed.save(processed_file, overwrite = True)

    # Process triggers (extract and convert)
    events, event_id = process_triggers(
        raw=processed, 
        convert=True, 
        critical_triggers=conditions,
        block_codes=block_codes,
        ignore_codes=action_codes,
    )

    # Epoch data and save epochs
    # NB: Rejection parameters differ depending on whether ICA is performed
    if ica:
        reject_epochs = reject_after_ica
    else:
        reject_epochs = reject
    
    epochs_file = EPOCHS_PATH / (subj_ID + "_epo.fif.gz")

    if epochs_file.is_file() and (compute_from_scratch is False): # don't recompute if file exists unless requested
        logger.info(f"Skipping epoching for participant {subj_ID}: output exists")
        epochs = mne.read_epochs(epochs_file)
    else:
        epochs = create_epochs(processed, 
                                subj = subj_ID, 
                                tmin = epoch_times['tmin'], 
                                tmax = epoch_times['tmax'],
                                events = events,
                                event_id = event_id, 
                                baseline = baseline,
                                reject = reject_epochs,
                                diagnostics_dir = DIAGNOSTICS_PATH / "epochs_dropped",
                                preproc_suffix = ica)
        make_parent_dir(epochs_file)
        epochs.save(epochs_file, overwrite = True)
    
    # Retrieve average voltage values for windows of interest
    # retrieve_window_avs(epochs, windows, subj_ID, WINDOWS_PATH / (subj_ID + ".csv"))

    # Create single subject averages
    erps = create_ss_avg(epochs, 
                         subj = subj_ID, 
                         conditions = conditions, 
                         av_path = AV_PATH, 
                         plot=True, 
                         plot_path = DIAGNOSTICS_PATH / "ss_avg_plots")

    # Evaluate subject's answers per question (result and reaction time) and write to CSV
    # NB: use processed (not raw), as raw is not read in when preprocessing is skipped
    trial_responses = get_trial_responses(
        raw=processed,
        critical_triggers=conditions,
        block_codes=block_codes,
        question_code=QUESTION_CODE,
        correct_code=CORRECT_ANSWER_CODE,
        incorrect_code=INCORRECT_ANSWER_CODE,
        timeout_code=ANSWER_TIMEOUT_CODE,
    )
    trial_responses_file = RESPONSES_PATH / (subj_ID + "_trial_responses.csv")
    make_parent_dir(trial_responses_file)
    trial_responses.to_csv(trial_responses_file, index=False)

    # Count subject's correct / incorrect / timed out answers, to aggregate over all subjects
    per_subject_responses[subj_ID] = evaluate_responses(trial_responses)

# Create dataframe of evaluated responses per participant and write to CSV
responses_df = pd.DataFrame.from_dict(per_subject_responses, orient="index")
responses_file = RESPONSES_PATH / "evaluated_responses.csv"
make_parent_dir(responses_file)
responses_df.to_csv(responses_file, index_label="subject")


#####  CREATE GRAND AVERAGES #####
grand_avs = create_grand_average(av_path = AV_PATH, 
                                 grand_path = GRAND_PATH, 
                                 conditions = conditions, 
                                 plot=True, 
                                 plot_path = PLOT_PATH, 
                                 plot_picks = plot_picks)

# close plots in memory
plt.close('all')


# Further steps:
# - Export windowed .csv data for statistical analysis