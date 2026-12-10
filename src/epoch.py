import pandas as pd
import mne

from src.utils import logger, make_parent_dir


def create_epochs(processed, subj, tmin, tmax, events, event_id, baseline = None, reject = None,
                  diagnostics_dir = None, preproc_suffix = None):
    """Create epochs from continuous EEG data

    Parameters:
    processed: preprocessed mne raw object
    subj: participant ID
    tmin: start of epoch (in s) relative to event onset
    tmax: end of epoch (in s) relative to event onset
    events: array of triggers (numpy.ndarray)
    event_id: dict of event codes to trigger mappings
    baseline: tuple (start, end) of baseline interval (in s) relative to event onset; default: None (no baseline correction)
    reject: dict of rejection thresholds; default: None (no rejection criteria applied)
    diagnostics_dir: path to directory for saving drop_log image; default: None (no drop_log images saved)
    preproc_suffix: suffix to indicate preprocessing options (typically ICA); default: None
    """

    epochs = mne.Epochs(processed, 
                     events = events, 
                     event_id = event_id, 
                     tmin =tmin,
                     tmax = tmax,
                     baseline = baseline,
                     reject = reject,
                     # handle duplicate triggers
                     event_repeated = "drop"
                     )

    epochs.drop_bad()                 
    
    if diagnostics_dir is not None:
        drop_log = epochs.plot_drop_log(show=False)
        drop_log_file = diagnostics_dir / (subj + "_" + str(preproc_suffix) + "_drop_log.png")
        make_parent_dir(drop_log_file)
        drop_log.savefig(drop_log_file)
        
    return epochs

def retrieve_window_avs(epochs, windows, subj, outfile):
    """Retrieve average voltage from specified windows. Simplified version of retrieve from philistine.mne

    Parameters:
    epochs: mne Epochs object
    windows: dict of window_name: window
    subj: string specifying participant ID
    outfile: filename for saving csv file
    """

    # extract data from epochs to pandas data frame
    epoch_data = epochs.to_data_frame()

    # initialise a list to store the dfs for each window
    av_dfs = []

    # compute average values per window
    for wname, wtimes in windows.items():
        logger.info(f"Averaging window {wname}: {wtimes[0]} to {wtimes[1]} s")
        epoch_data_truncated = epoch_data[(epoch_data['time'] >= wtimes[0]) & (epoch_data['time'] <= wtimes[1])]
        epoch_data_truncated = epoch_data_truncated.drop(columns=['time'])
        epoch_data_av = epoch_data_truncated.groupby(['condition', 'epoch'], as_index = False).agg('mean')
        epoch_data_av["wname"] = wname
        epoch_data_av["wtimes"] = f"{wtimes[0]}..{wtimes[1]}"
        epoch_data_av["subj"] = subj

        av_dfs.append(epoch_data_av)
    
    # concatenate individual window data frames
    all_wins = pd.concat(av_dfs)
    all_wins.reset_index(drop = True, inplace = True)
    
    # write to csv
    make_parent_dir(outfile)
    all_wins.to_csv(outfile, sep=',')

