import mne


def create_epochs(processed, subj, tmin, tmax, event_id = None, baseline = None, reject = None,
                  diagnostics_dir = None, preproc_suffix = None):
    """Create epochs from continuous EEG data

    Parameters:
    processed: preprocessed mne raw object
    subj: participant ID
    tmin: start of epoch (in s) relative to event onset
    tmax: end of epoch (in s) relative to event onset
    event_id: dict of event codes to trigger mappings; default: None (use automatically extracted event_id)
    baseline: tuple (start, end) of baseline interval (in s) relative to event onset; default: None (no baseline correction)
    reject: dict of rejection thresholds; default: None (no rejection criteria applied)
    diagnostics_dir: path to directory for saving drop_log image; default: None (no drop_log images saved)
    preproc_suffix: suffix to indicate preprocessing options (typically ICA); default: None
    """

    # extract events and event_id
    events, default_id = mne.events_from_annotations(processed)

    if event_id:
        event_id_epoch = event_id
    else:
        event_id_epoch = default_id

    epochs = mne.Epochs(processed, events, event_id_epoch, 
                     tmin =tmin,
                     tmax = tmax,
                     baseline = baseline,
                     reject = reject
                     )

    epochs.drop_bad()                 
    
    drop_log = epochs.plot_drop_log(show=False)
    drop_log.savefig(diagnostics_dir / (subj + "_" + str(preproc_suffix) + "_drop_log.png"))
        
    return epochs
