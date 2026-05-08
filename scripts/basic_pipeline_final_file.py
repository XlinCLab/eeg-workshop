from mini_mne import SimpleRaw, SimpleEpoch, plot_evokeds
from pathlib import Path

# Parameters
filter_settings = {"l_freq": 0.1,
                   "h_freq": 30}

reref_params = ["ReRef"]

epoch_times = {"tmin": -0.2,
               "tmax": 1}

reject = {"eeg": 150e-6}
         # "eog": 250e-6}

baseline = None # (-0.2,0)

conditions = {"ANT": 116,
              "REL": 126,
              "NON": 136}

# Paths
raw_path = Path("data/raw")

# define a preprocessing function
def preprocess(raw, filter_settings, reref_params):
    raw_reref = raw.re_reference(reref_params)
    raw_filtered = raw_reref.filter(
                                    l_freq = filter_settings['l_freq'],
                                    h_freq = filter_settings['h_freq'])
    return raw_filtered

# create a raw object from a file on disk
raw_filename = raw_path / "antOB_0001.vhdr"
raw = SimpleRaw(raw_filename)

preprocessed = preprocess(raw, 
                        filter_settings=filter_settings, 
                        reref_params=reref_params)

# extract events and event_id
events, event_id = preprocessed.get_events()

epochs = SimpleEpoch(preprocessed, events, conditions, 
                     tmin = epoch_times['tmin'],
                     tmax = epoch_times['tmax'],
                     baseline = baseline,
                     reject = reject
                     )

erps = {c: epochs[c].average() for c in conditions}

picks = ["Cz"]

plot_evokeds(erps, picks=picks, invert_y=True)
