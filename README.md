# Arctic Cyclone Predictability Analysis

This repository contains analysis scripts used for the study **Mechanism-Dependent Predictability of Arctic Cyclones in Physics-Based and Machine Learning Forecasts** by Yang et al. The manuscript was submitted to Monthly Weather Review in 2026 and is currently under review.

## Repository Contents

- Script for deriving mean sea level pressure from NeuralGCM output
- Cyclone tracking scripts
- Track climatology diagnostics script used for track filtering
- Composite generation scripts
- Plotting scripts for manuscript main-text and supplemental figures
- Processed cyclone tracks and a list of all cyclones analyzed

## Additional Data

Large supporting datasets are provided through Google Drive: https://drive.google.com/drive/folders/1y_MM-G6Ka89KuK5BVz9LXZmgvPNRYYJV

- Cyclone-centered composite datasets, including SLP and 925-hPa variables
- Coarsened ensemble-mean SLP forecasts used for the overall comparison in the supplemental figure 1

## Notes for Model Runs

This repository is intended to document and reproduce the analysis workflow used in the manuscript. It includes processed cyclone-track and composite datasets needed to reproduce the manuscript figures, together with scripts documenting the tracking, track-filtering, composite-analysis, and plotting workflows.

Some additional preprocessing scripts are included when they were needed for the analysis workflow. For example, the repository includes a script that derives mean sea level pressure from NeuralGCM output before cyclone tracking.

For machine-learning model forecasts, this study directly uses established public model-running workflows and documentation:

- GenCast: https://github.com/google-deepmind/weathernext/blob/main/docs/cloud_vm_setup.md
- NeuralGCM: https://neuralgcm.readthedocs.io/en/latest/inference_demo.html
- AIFS: https://huggingface.co/ecmwf/aifs-ens-1.0/blob/main/run_AIFS_ENS_v1.ipynb

ERA5 reanalysis data are available from the NCAR CISL Research Data Archive (RDA): https://gdex.ucar.edu/

IFS ensemble forecast data are accessible through the THORPEX Interactive Grand Global Ensemble archive (TIGGE): https://apps.ecmwf.int/datasets/data/tigge/

Full raw model-output files are not archived in this repository because only a limited subset of variables and time steps was used in the analysis, and the complete output files are extremely large. To run the forecast models, users should consult the sample code and documentation from each model developer. Users may also need to resolve file paths, environment settings, dependency installation, and input/output configurations for their own computing systems.

We link to the official model documentation rather than uploading separate model-running code here because the remaining implementation differences mainly involve system-dependent environment configuration, dependency installation, and input/output handling.