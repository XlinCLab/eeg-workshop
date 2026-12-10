from pathlib import Path


def make_parent_dir(file) -> Path:
    """Create the directory a file will be written to, if it doesn't exist yet.
    Returns the path of that directory."""
    directory = Path(file).parent
    directory.mkdir(parents=True, exist_ok=True)
    return directory
