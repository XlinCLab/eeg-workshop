from mini_mne import SimpleRaw, SimpleEpoch, plot_evokeds, grand_average
from pathlib import Path
import matplotlib.pyplot as plt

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

# Participant files
# participants = [
#     '0001',
#     '0002',
#     '0003',
#     #'0004',  # NB: participant 0004 has very messy data causing an epoch to be empty, skip this participant for now
#     '0005',
# ]
participant_files = raw_path.glob("antOB_*.vhdr")
exclude = ["antOB_0004"]

# Create dictionary of single participant averages
ss_avs = {c: [] for c in conditions}

# define a preprocessing function
def preprocess(raw, filter_settings, reref_params):
    raw_reref = raw.re_reference(reref_params)
    raw_filtered = raw_reref.filter(
                                    l_freq = filter_settings['l_freq'],
                                    h_freq = filter_settings['h_freq'])
    return raw_filtered

for p_file in participant_files:
    if p_file.stem in exclude:
        print(f"Excluding participant file: {p_file.stem}")
        continue
    # create a raw object from a file on disk
    #raw_filename = raw_path / ("antOB_" + p + ".vhdr")
    print(f"Processing participant file: {p_file.stem}")
    raw = SimpleRaw(p_file)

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
    for c in conditions:
        ss_avs[c].append(erps[c])

grand_avs = {c: grand_average(ss_avs[c]) for c in conditions}

picks = ["Cz"] # NB: Ina said that Pz is actually a better choice to reveal the pattern in the data, but not important for understanding the processing

plot_evokeds(grand_avs, picks=picks, invert_y=True, show=False)
output_path = Path("outputs")
grand_mean_outfile = output_path / "grand_mean_erp.png"
plt.savefig(grand_mean_outfile)
plt.close('all')
