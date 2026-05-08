import mne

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
                print("Can't rereference to mastoids: both mastoids marked as bad")
            else:
                # only keep "non-bad" mastoid channel for rereferencing
                mastoids = [c for c in mastoid_chans if c not in raw.info['bads']]
                raw.set_eeg_reference(ref_channels = mastoids)
                raw.set_channel_types({m: 'misc' for m in mastoids})
    
    elif type == 'old_BV':
        online_reference = "A1"
        raw.add_reference_channels(online_reference)
        new_refs = mastoid_chans + [online_reference]
        raw.set_eeg_reference(new_refs)
        raw.set_channel_types({m: 'misc' for m in new_refs})
    
    else: # create an average reference as the default
        raw.set_eeg_reference(ref_channels = 'average')
               
    return raw

def preproc(raw, montage = "standard_1020", reref = None, mastoid_chans = None,
            l_freq = 0.1, h_freq = 30):
    """Preprocess raw EEG data
    Parameters:
    raw: mne raw object
    montage: string desribing a valid MNE montage (default: standard_1020)
    reref: reference to apply; 'mastoids', 'old_BV' (adds online reference channel) or None (default; applies an average reference)
    mastoid_chans: list of mastoid channels (default None); must be supplied with type='mastoids' or 'old_BV'
    l_freq: low frequency filter cutoff (default: 0.1)
    h_freq: high frequency filter cutoff (deafult: 30)
    """
    
    # re-reference
    raw = rereference(raw, type = reref, mastoid_chans = mastoid_chans)

    # set montage
    montage = mne.channels.make_standard_montage(montage)
    raw.set_montage(montage, on_missing="warn")

    # filter
    raw.filter(l_freq = l_freq, h_freq = h_freq)

    return raw

