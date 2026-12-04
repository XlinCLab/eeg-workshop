#!/usr/bin/env bash

python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Download the sample EEG data, which is stored with Git LFS
if git lfs version > /dev/null 2>&1; then
    git lfs install --local
    git lfs pull
else
    echo "Git LFS is not installed, so the sample EEG data was not downloaded." >&2
    echo "Install it from https://git-lfs.com, then run this script again." >&2
fi
