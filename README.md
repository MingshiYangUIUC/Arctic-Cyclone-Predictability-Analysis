# Arctic Cyclone Predictability Analysis

This repository contains analysis scripts used for the study *Mechanism-Dependent Predictability of Arctic Cyclones in Physics-Based and Machine Learning Forecasts*. The scripts conduct cyclone tracking, track-quality control, composite analysis, and figure plotting using preprocessed cyclone-track and composite datasets.

The repository also includes track-climatology analysis used to identify and rule out spurious tracks. These diagnostics evaluate whether detected tracks exhibit unrealistic propagation behavior, pressure changes, or other track characteristics relative to the reference cyclone climatology.

## Code and Data for Model Running

For machine-learning model forecasts, this study directly uses established public model-running workflows and documentation:

- GenCast: https://github.com/google-deepmind/weathernext/blob/main/docs/cloud_vm_setup.md
- NeuralGCM: https://neuralgcm.readthedocs.io/en/latest/inference_demo.html
- AIFS: https://huggingface.co/ecmwf/aifs-ens-1.0/blob/main/run_AIFS_ENS_v1.ipynb

IFS forecast data and ERA5 reanalysis are listed in the manuscript Data Availability Statement and were downloaded directly from online archives.

Full raw model-output files are not archived in this repository because only a limited subset of variables and time steps was used in the analysis, while the complete output files are extremely large. Instead, this repository archives the processed cyclone-track and composite datasets needed to reproduce the manuscript figures, together with scripts documenting the tracking, track-filtering, composite-analysis, and plotting workflows.

We link to the official model documentation rather than uploading separate model-running code here because the remaining implementation differences mainly involve environment configuration, dependency installation, and input/output handling. These components are system-dependent and would need to be modified for most users when reproducing or extending the analysis.

Some additional preprocessing scripts are included when they were needed for the analysis workflow. For example, the repository includes a script that derives mean sea level pressure from NeuralGCM output before cyclone tracking.

## Repository Contents

- Script for deriving mean sea level pressure from NeuralGCM output
- Cyclone-tracking scripts
- Track-climatology diagnostics used for track filtering
- Composite-generation scripts
- Plotting scripts for manuscript main-text and supplemental figures
- Processed cyclone-track and composite datasets used for figure generation

## Additional Data

Large supporting datasets are provided through Google Drive: [insert link here]
- Cyclone-centered composite datasets, including SLP and 925-hPa variables
- Ensemble-mean SLP forecasts used for the overall comparison in the supplemental information

## Notes

The scripts are intended to document and reproduce the analysis workflow used in the manuscript. To run the forecast models, users should consult the sample code and documentation from each model developer. Users may also need to adjust file paths, environment settings, and input/output configurations for their own computing systems.