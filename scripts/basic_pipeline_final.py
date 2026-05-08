from mini_mne import SimpleRaw, SimpleEpoch, plot_evokeds

# Parameters
filter_settings = {"l_freq": 0.1,
                   "h_freq": 30}

reref_params = None

epoch_times = {"tmin": -0.2,
               "tmax": 1}

reject = {"eeg": 150e-6,
          "eog": 250e-6}

baseline = (-0.2,0)

conditions = ["compatible", "incompatible"]

raw = SimpleRaw()

# define a preprocessing function
def preprocess(raw, filter_settings, reref_params):
    raw_reref = raw.re_reference(reref_params)
    raw_filtered = raw_reref.filter(
                                    l_freq = filter_settings['l_freq'],
                                    h_freq = filter_settings['h_freq'])
    return raw_filtered

preprocessed = preprocess(raw, 
                        filter_settings=filter_settings, 
                        reref_params=reref_params)

# extract events and event_id
events, event_id = preprocessed.get_events()

epochs = SimpleEpoch(preprocessed, events, event_id, 
                     tmin = epoch_times['tmin'],
                     tmax = epoch_times['tmax'],
                     baseline = baseline,
                     reject = reject
                     )

erps = {c: epochs[c].average() for c in conditions}

picks = ["Fz", "Cz", "Pz"]

plot_evokeds(erps, picks=picks, axes="topo", invert_y=True)
