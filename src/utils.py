import logging
from pathlib import Path

# Logger for the pipeline's own messages, shared by all scripts and modules: from src.utils import logger
# NB: a handler of its own rather than logging.basicConfig, as MNE logs through its own handler
# and would otherwise print each of its messages twice
logger = logging.getLogger("eeg_pipeline")
logger.setLevel(logging.INFO)
# don't pass messages on to the root logger too: some imported packages (e.g. pyprep) add a handler there
logger.propagate = False
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(_handler)


def make_parent_dir(file) -> Path:
    """Create the directory a file will be written to, if it doesn't exist yet.
    Returns the path of that directory."""
    directory = Path(file).parent
    directory.mkdir(parents=True, exist_ok=True)
    return directory
