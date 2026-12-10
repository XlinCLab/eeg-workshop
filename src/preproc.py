import mne
import matplotlib.pyplot as plt
from pyprep import NoisyChannels
from autoreject import get_rejection_threshold
from mne.preprocessing import ICA
from mne.preprocessing import create_eog_epochs
# import csv
from pathlib import Path
from typing import Literal

from src.utils import logger

bad_option_ransac = Literal["Ransac"]
ica_types = Literal["label","eog"]

def rereference(raw, type = None, mastoid_chans = None):
    """Rereference raw data to mastoids or average reference
    Parameters:
    raw: mne raw object
    type: reference to apply; 'mastoids', 'old_BV' (adds online reference channel) or None (applies an average reference)
    mastoid_chans: list of mastoid channels (default None); must be supplied with type='mastoids' or 'old_BV'
    """
    if type == 'mastoids':
        # check that a list of mastoid channels has been supplied
        if mastoid_chans is None:
            raise TypeError('No mastoid channels supplied')
        else:
            # check whether all mastoid channels have been marked as bad (hopefully not)
            if all(c in raw.info['bads'] for c in mastoid_chans):
                logger.warning("Can't rereference to mastoids: both mastoids marked as bad")
            else:
                # only keep "non-bad" mastoid channel for rereferencing
                mastoids = [c for c in mastoid_chans if c not in raw.info['bads']]
                raw.set_eeg_reference(ref_channels = mastoids)
                raw.set_channel_types({m: 'misc' for m in mastoids})
    
    elif type == 'old_BV':
        online_reference = "A2"
        raw.add_reference_channels(online_reference)
        new_refs = mastoid_chans + [online_reference]
        raw.set_eeg_reference(new_refs)
        raw.set_channel_types({m: 'misc' for m in new_refs})
    
    else: # create an average reference as the default
        raw.set_eeg_reference(ref_channels = 'average')
               
    return raw


def set_bads(raw, bads: list | bad_option_ransac | None = None):
    """Set up montage and determine bad channels
    Parameters:
    raw: mne raw object
    bads: whether to automatically detect bad channels; options: list of bad channels, "Ransac", None (default)
    """

    if bads == "Ransac":
        # identify bad channels using Ransac from the pyprep package
        # from https://pyprep.readthedocs.io/en/latest/auto_examples/run_ransac.html
        nd = NoisyChannels(raw, random_state=1337)
        nd.find_bad_by_ransac(channel_wise=True)
        logger.info(f"Found bad channels: {nd.bad_by_ransac}")
        bads_list = nd.bad_by_ransac
    # if no information is provided (default) set to empty list
    elif bads is None:
        bads_list = []
    # if a list is provided, use this
    elif isinstance(bads, list):
        bads_list = bads
    # raise an error if none of the three supported options was provided
    else:
        raise TypeError("Unsupported format of bads provided; expected list of bad channels or 'Ransac'")

    raw.info['bads'] = bads_list

    return raw


def apply_ica_correction(raw, subj, ica_type: ica_types = "eog", ica_dir = None, reject = None, n_jobs = -1):

    """Compute ICA-based EOG correction (NB: assumes there are EOG channels in order to compute correlation of events with those channels to identify eye-based signals)
    Parameters:
    raw: mne raw object
    subj: participant ID
    ica_type: type of ICA correction to apply; one of 'label' (for mne_icalabel) or 'eog' (for EOG correlation) (default: 'eog')
    ica_dir: directory for saving ica diagnostics (default: None = don't save)
    reject: dict of rejection parameters | None (default); if None, uses get_rejection_threshold from the autoreject package
    n_jobs: number of parallel jobs to use (default: -1 = detects max number automatically)
    """

    
    # set average reference (recommended for icalabel; shouldn't interfere with eog option)
    raw.set_eeg_reference(ref_channels = 'average')

    # apply filter to copy of the raw data
    # copy needed because 1.0 Hz high-pass is too high for normal processing but required for ICA
    # dict for determining appropriate (recommended) high-frequency cutoff depending on the type of ICA
    hfreq_options = {"label": 100.0,
                     "eog": 40.0}
    lfreq = 1.0
    raw_filtered =  raw.copy().filter(lfreq, hfreq_options[ica_type],
                     l_trans_bandwidth='auto',
                     h_trans_bandwidth='auto',
                     filter_length='auto',
                     method='fir',
                     fir_window='hamming',
                     phase='zero',
                     n_jobs=n_jobs)

    ica_picks = mne.pick_types(raw_filtered.info, eeg=True, eog=False, misc=False, stim=False, exclude='bads')

    # use specified rejection thresholds if provided
    if reject:
        reject_ica = reject
    
     # otherwise set up evenly spaced epochs for estimating rejection thresholds
    else:
        epochs = mne.make_fixed_length_epochs(raw_filtered, duration=3, preload=True)

        # get rejection threshold using the Autoreject package
        reject_ica = get_rejection_threshold(epochs, ch_types='eeg')

    if ica_type == "eog":
        #set ICA parameters
        method = 'fastica'
        decim = 3
        random_state = 23
        ica = ICA(n_components=None, method=method, random_state=random_state)

        #Fit ICA
        try:
            ica.fit(raw_filtered, picks=ica_picks, decim=decim, reject=reject_ica)
        except RuntimeError:
            logger.warning("Problem with rejection thresholds: abandoning ICA")
            return raw

        #Find EOG artefacts
        eog_average = create_eog_epochs(raw_filtered, reject=reject_ica, picks=ica_picks).average()
        eog_epochs = create_eog_epochs(raw_filtered, reject=reject_ica)

        try:
            eog_inds, scores = ica.find_bads_eog(eog_epochs)
        except Exception: # TODO should replace with more specific exception if possible
            logger.warning("Couldn't identify any EOG events: abandoning ICA")
            return raw
        
        exclude_idx = eog_inds
        overlay_target = eog_average
        comps = ica.labels_
    
    elif ica_type == "label":
        raise NotImplementedError("mne_icalabel is not implemented yet")

    # apply ICA to (another copy of the) original raw data
    reconst_raw = raw.copy()
    ica.apply(reconst_raw, exclude=exclude_idx)
    
    # If directory for ICA diagnostics was provided
    #Plot components identified as corresponding to EOG artefacts and overlays
    if ica_dir:
        ica_dir = Path(ica_dir)
        ica_dir.mkdir(parents=True, exist_ok=True)
        ica_overlay_name = ica_dir / (subj + '_ica_' + ica_type + '_overlay.png')
        ica.plot_overlay(overlay_target, exclude=exclude_idx, show=False).savefig(ica_overlay_name)

        comp_plots = ica.plot_components(show=False)
        if isinstance(comp_plots, list):
            for index, plot in enumerate(comp_plots, start = 1):
                ic_comp_plotname = ica_dir / (subj + '_ica_' + ica_type + '_ic_comp_' + str(index) + '.png')
                plot.savefig(ic_comp_plotname)
        else:
            ic_comp_plotname = ica_dir / (subj + '_ica_' + ica_type + '_ic_comp.png')
            comp_plots.savefig(ic_comp_plotname)

        try:
            for comp in range(len(exclude_idx)):
                index = str(comp+1)
                ica_plot_name =  ica_dir / (subj + '_ica_plot_' + ica_type + '_' + index + '.png')
                ica.plot_properties(eog_epochs, picks=eog_inds, psd_args={'fmax':35.}, image_args={'sigma':1.}, show=False)[comp].savefig(ica_plot_name)
        except Exception: # TODO should replace with more specific exception if possible
            logger.warning("Error plotting ICA components", exc_info=True)

        plt.close('all')

    #Record components
    # comps = ica.labels_
    # ica_comp_filename =  ica_dir / (subj + '_ica_comps.csv')
    # with open(ica_comp_filename, 'w') as csvfile:
    #     icawriter = csv.writer(csvfile)
    #     for key, val in comps.items():
    #         icawriter.writerow([key, val])

    return reconst_raw, comps

def preproc(raw, subj, montage = "standard_1020", reref = None, mastoid_chans = None,
            ica: ica_types | None = None, ica_dir = None, ica_reject = None,
            bads = None, l_freq = 0.1, h_freq = 30, n_jobs = -1):
    """Preprocess raw EEG data
    Parameters:
    raw: mne raw object
    subj: subject ID (string)
    montage: string desribing a valid MNE montage (default: standard_1020)
    reref: reference to apply; 'mastoids', 'old_BV' (adds online reference channel) or None (default; applies an average reference)
    mastoid_chans: list of mastoid channels (default None); must be supplied with type='mastoids' or 'old_BV'
    bads: list of bad channels (default None) or 'Ransac' if automatic detection is desired
    ica: whether to apply an ICA-based artefact correction; 'eog', 'label' or None (default = no ICA applied)
    ica_dir: directory for ICA diagnostics (default: None)
    ica_reject: dictionary of rejection thresholds for ICA (default: None)
    l_freq: low frequency filter cutoff (default: 0.1)
    h_freq: high frequency filter cutoff (default: 30)
    n_jobs: number of parallel jobs to use (default: -1 = detects max number automatically)
    """

    # set montage
    montage = mne.channels.make_standard_montage(montage)
    raw.set_montage(montage, on_missing="warn")

    # set or detect bad electrodes
    set_bads(raw, bads)

    # apply ICA-based artefact correction if desired
    if ica:
        raw_temp, ica_comps = apply_ica_correction(raw, subj, ica_type = ica, ica_dir = ica_dir, 
                                                   reject = ica_reject, n_jobs = n_jobs)

    else:
        raw_temp = raw.copy()
    
    # re-reference
    raw_rereferenced = rereference(raw_temp, type = reref, mastoid_chans = mastoid_chans)

    # filter
    raw_filtered = raw_rereferenced.filter(l_freq = l_freq, h_freq = h_freq, n_jobs = n_jobs)

    # interpolate bad electrodes and remove from info
    raw_filtered.interpolate_bads(reset_bads = True)

    return raw_filtered

