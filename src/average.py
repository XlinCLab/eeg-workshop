import mne
import matplotlib.pyplot as plt

def create_ss_avg(epochs, subj, conditions, av_path, plot=False, plot_path=None, plot_picks=None):
    # create an average per condition
    erps = {c: epochs[c].average() for c in conditions}

    for condition, av in erps.items():
        # save each ss average to file
        av.save(av_path / (subj + "_" + condition + "_ave.fif.gz"), overwrite = True)

    if plot:
        if plot_path is None:
            raise FileNotFoundError("No path specified for saving ss_avg plots")

        mne.viz.plot_compare_evokeds(erps, picks = plot_picks, invert_y = True, 
                                     axes = "topo", show = False)
        
        plt.savefig(plot_path / (subj + "ss_av.png"), dpi = 200)

    return erps

def create_grand_average(av_path, grand_path, conditions, plot=False, plot_path=None, plot_picks=None):

    # Get list of single subject average files
    av_files = {cond: list(av_path.glob( "*" + cond + "_ave.fif.gz")) for cond in conditions}

    # Read in single subject averages
    ss_avs = {cond: [] for cond in conditions}
    for cond in conditions:
        ss_avs[cond] = [mne.read_evokeds(file, condition = 0) for file in av_files[cond]]


    # Compute grand average
    grand_avs = {cond: mne.grand_average(ss_avs[cond]) for cond in conditions}

    for condition, av in grand_avs.items():
        # save each grand average to file
        av.save(grand_path / (condition + "_grand_ave.fif.gz"), overwrite = True)

    if plot:
        if plot_path is None:
            raise FileNotFoundError("No path specified for saving grand average plot")

        mne.viz.plot_compare_evokeds(grand_avs, picks = plot_picks, invert_y = True, 
                                     axes = "topo", show = False)
        
        plt.savefig(plot_path / ("grand_av.png"), dpi = 200)

    return grand_avs
