import mne
from mne_bids import write_raw_bids, BIDSPath


def bids_conversion(filename, output_path, task, eog=None, mastoids=None, triggers=None, session=None, run=None, line_freq=50,overwrite=True): 
    """
    Convert to BIDS format
    """
    # extract participant ID
    subj = filename.stem
    
    # read raw file
    raw = mne.io.read_raw(filename, eog = eog, misc = mastoids)

    raw.info['line_freq'] = line_freq  # specify power line frequency as required by BIDS

    try:
        bids_path = BIDSPath(subject=subj, session=session, 
                        task=task, run=run, root=output_path)
    except ValueError: # suggests that a problematic character was part of the subj ID (-,_,/)
        subj = "".join(filter(str.isdigit, subj))
        bids_path = BIDSPath(subject=subj, session=session, 
                        task=task, run=run, root=output_path)

    events,event_id = mne.events_from_annotations(raw, event_id = 'auto')

    if triggers is None:
        event_id_new = event_id
    else:
        event_id_new = {triggers[id]: trigger for (id,trigger) in event_id.items()}


    write_raw_bids(raw, bids_path, events=events,event_id=event_id_new, overwrite=overwrite,
                   allow_preload = True, format = "BrainVision")






