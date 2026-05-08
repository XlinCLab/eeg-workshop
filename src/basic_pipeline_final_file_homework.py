import os
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from mini_mne import SimpleEpoch, SimpleRaw, grand_average, plot_evokeds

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

# create a raw object from all files on disk
eeg_raw_files = [f for f in os.listdir(raw_path) if f.endswith('.vhdr')]
all_participants_erps = defaultdict(lambda: [])
for eeg_raw_file in eeg_raw_files:
    raw_filename = raw_path / eeg_raw_file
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

    erps = {
        c: epochs[c].average() for c in conditions
        # NB: some epochs were empty, the following skips empty epochs but unsure whether it is valid to do so or if the fact that they are empty is a problem
        if len(epochs[c].event_types) > 0
    }

    # Save ERPs for this file/participant
    for condition, evokeds in erps.items():
        all_participants_erps[condition].append(evokeds)

grand_averaged_erps = {
    c: grand_average(all_participants_erps[c]) for c in conditions
}

picks = ["Cz"]

plot_evokeds(grand_averaged_erps, picks=picks, invert_y=True, show = False)
output_path = Path("outputs")
grand_mean_outfile = output_path / "grand_mean_erp_homework.png"
plt.savefig(grand_mean_outfile)
plt.close('all')
