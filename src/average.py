import mne
import matplotlib.pyplot as plt

from src.utils import make_parent_dir


def condition_colors(conditions):
    """Assign each condition its own color, as MNE's default color cycle only has 10.
    Returns None (MNE's default colors) for up to 10 conditions."""
    conditions = list(conditions)
    if len(conditions) <= 10:
        return None
    if len(conditions) <= 20:
        # tab20 alternates dark and light shades of 10 hues: use all dark shades first
        tab20 = plt.get_cmap("tab20").colors
        palette = tab20[0::2] + tab20[1::2]
    else:
        cmap = plt.get_cmap("gist_rainbow")
        palette = [cmap(i / (len(conditions) - 1)) for i in range(len(conditions))]
    return dict(zip(conditions, palette))


def create_ss_avg(epochs, subj, conditions, av_path, plot=False, plot_path=None, plot_picks=None):
    # create an average per condition
    erps = {c: epochs[c].average() for c in conditions}

    av_path.mkdir(parents=True, exist_ok=True)
    for condition, av in erps.items():
        # save each ss average to file
        av.save(av_path / (subj + "_" + condition + "_ave.fif.gz"), overwrite = True)

    if plot:
        if plot_path is None:
            raise FileNotFoundError("No path specified for saving ss_avg plots")

        mne.viz.plot_compare_evokeds(erps, picks = plot_picks, invert_y = True, 
                                     colors = condition_colors(erps),
                                     axes = "topo", show = False)
        
        plot_file = plot_path / (subj + "ss_av.png")
        make_parent_dir(plot_file)
        plt.savefig(plot_file, dpi = 200)

    return erps

def create_grand_average(av_path, grand_path, conditions, plot=False, plot_path=None, plot_picks=None):

    # Get list of single subject average files
    # NB: "_" before the condition name, so that e.g. MATCH_AGENT_PRONOMEN doesn't also match MISMATCH_AGENT_PRONOMEN files
    av_files = {cond: list(av_path.glob( "*_" + cond + "_ave.fif.gz")) for cond in conditions}

    # Read in single subject averages
    ss_avs = {cond: [] for cond in conditions}
    for cond in conditions:
        ss_avs[cond] = [mne.read_evokeds(file, condition = 0) for file in av_files[cond]]


    # Compute grand average
    grand_avs = {cond: mne.grand_average(ss_avs[cond]) for cond in conditions}

    grand_path.mkdir(parents=True, exist_ok=True)
    for condition, av in grand_avs.items():
        # save each grand average to file
        av.save(grand_path / (condition + "_grand_ave.fif.gz"), overwrite = True)

    if plot:
        if plot_path is None:
            raise FileNotFoundError("No path specified for saving grand average plot")

        mne.viz.plot_compare_evokeds(grand_avs, picks = plot_picks, invert_y = True, 
                                     colors = condition_colors(grand_avs),
                                     axes = "topo", show = False)
        
        plot_file = plot_path / "grand_av.png"
        make_parent_dir(plot_file)
        plt.savefig(plot_file, dpi = 200)

    return grand_avs
