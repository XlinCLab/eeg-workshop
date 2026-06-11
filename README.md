# Basic EEG preprocessing pipeline for ERPs

This repository contains a basic preprocessing pipeline for scalp EEG data and event-related potentials (ERPs). It was created for a series of EEG analysis workshops at the University of Cologne in 2026 by Ina Bornkessel-Schlesewsky (ina.bornkessel-schlesewsky@adelaide.edu.au)

## Directory structure

Application of the pipeline presupposes the following directory structure:

.
├── create_project_dirs.py
├── data
│   ├── diagnostics
│   │   ├── epochs_dropped
│   │   ├── ica
│   │   └── ss_avg_plots
│   ├── epochs
│   ├── evokeds
│   ├── grand_avs
│   ├── processed
│   ├── raw_bids
│   ├── sourcedata
│   └── windows
├── outputs
│   └── plots
├── README.md
├── run_eeg_pipeline.py
└── src
    ├── average.py
    ├── bids.py
    ├── epoch.py
    ├── preproc.py
    └── triggers.py

Run create_project_dirs.py to create this directory structure.

## Pipeline

`run_eeg_pipeline.py` runs the entire preprocessing pipeline including BIDS-conversion, data cleaning, epoching, single-subject and grand-averaging, basic trigger conversion and extraction of singe-trial window averages for statistical analysis.

It draws on helper functions from the modules in the src subdirectory.