from pathlib import Path

for data_subdir in ["sourcedata", "raw_bids", "processed", 
                    "epochs", "evokeds", "grand_avs", "windows",
                    "diagnostics/epochs_dropped", "diagnostics/ica", 
                    "diagnostics/ss_avg_plots"]:
    d = Path("trace-data") / data_subdir
    d.mkdir(parents=True, exist_ok=True)

Path("outputs/plots").mkdir(parents=True, exist_ok=True)

Path("src").mkdir(parents=True, exist_ok=True)