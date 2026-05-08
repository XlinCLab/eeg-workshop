#################################
## Basic pipeline from day 1   ##
## with small modifications   ##
################################

# import classes and functions
from mini_mne import SimpleRaw, SimpleEpoch, plot_evokeds
import matplotlib.pyplot as plt
# use Path objects rather than strings as paths
# see https://realpython.com/python-pathlib/
from pathlib import Path

## Set parameters
output_path = Path("outputs")

## Raw data ##

# create a raw object from sample MNE data (ERP CORE dataset Flanker task subj 1)
raw = SimpleRaw()

# create a PSD plot
raw.plot_psd(fmin = 0, fmax = 80, show = False)
psd_outfile =  output_path / "raw_psd.png"
plt.savefig(psd_outfile)

# extract events and event_id
events, event_id = raw.get_events()

## Epochs ##

# create epochs
epochs = SimpleEpoch(raw, events, event_id, tmin = -0.2, tmax = 1,
                     baseline = (-0.2,0))


## Evokeds ##

# create an Evoked object by averaging
# in the first instance, we average over all events (not very useful)
erps_all_events = epochs.average()

# this creates a SimpleEvoked object
print(type(erps_all_events))

plot_evokeds(erps_all_events, show = False)
grand_mean_outfile = output_path / "grand_mean_erp.png"
plt.savefig(grand_mean_outfile)


# use a for-loop to create separate evoked objects for stimulus and reponse events
# first create a list of conditions
conditions = ['stimulus', 'response']

# initialise an empty list which we will populate with our evoked objects
erps = []

# loop through the conditions and create an evoked object for each one
# by subsetting the epochs and averaging
for condition in conditions:
    print(f"Creating average for {condition=}")
    av = epochs[condition].average()

    erps.append(av)

# check that the length of our erps list matches what we expect
print(len(erps))

# plot
plot_evokeds(erps, show = False)
stim_response_outfile = output_path / "stim_resp_erp_v1.png"
plt.savefig(stim_response_outfile)

# close all figure windows to free memory
plt.close('all')
