from mini_mne import SimpleRaw


def preprocess(raw: SimpleRaw, filter_settings, reref_params):
    raw_reref = raw.re_reference(reref_params)
    raw_filtered = raw_reref.filter(
                                    l_freq = filter_settings['l_freq'],
                                    h_freq = filter_settings['h_freq'])
    return raw_filtered
