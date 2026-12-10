import mne
from pathlib import Path
from src.bids import bids_conversion
from src.utils import logger


# Electrode types
eog = ["EOGli", "EOGre", "EOGob", "EOGun"]
mastoids = ["ReRef"]

# Paths
DATA_PATH = Path("data")
RAW_PATH = DATA_PATH / "raw"
BIDS_PATH = DATA_PATH / "raw_bids"

# List of raw input files
raw_files = [r for r in RAW_PATH.glob("*.vhdr")]

for r in raw_files:
    # extract participant ID
    subj_ID = r.stem
    logger.info(f"Processing participant {subj_ID}")

    # read raw file
    raw = mne.io.read_raw(r, eog = eog, misc = mastoids)

    # convert to BIDS and write to BIDS directory
    bids_conversion(raw, BIDS_PATH, subj_ID, task = "langproc")




