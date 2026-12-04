# Arctic Cyclone Predictability Analysis

This repository contains analysis scripts used for the study **How Skillful Are Physics-Based and Machine Learning Models at Forecasting Arctic Cyclones?** by Mingshi Yang, Zhuo Wang, James D. Doyle, John E. Walsh, and Peter M. Finocchio. The manuscript was submitted to Monthly Weather Review in 2026 and is currently under review.

The current version of the repository corresponds to the second manuscript revision (R2). Compared with the first revision (R1), all forecast models are evaluated at 6-hourly intervals, and the analysis workflow and supporting datasets have been updated accordingly. GenCast, which was included in R1, has been removed from the R2 analysis, while FuXi-ENS has been added.

## Repository Contents

- Script for deriving mean sea level pressure from NeuralGCM output
- Cyclone tracking scripts
- Composite generation scripts and the script for precomputing plot-needed data from large composite datasets
- Plotting scripts for manuscript main-text and supplemental figures, together with the processed cyclone tracks and precomputed data needed to reproduce these figures

## Additional Data

Large supporting datasets are provided through Google Drive: https://drive.google.com/drive/folders/1y_MM-G6Ka89KuK5BVz9LXZmgvPNRYYJV

The Google Drive folder contains supporting datasets for all manuscript revisions (R1 and R2), organized separately by version.

- Cyclone-centered composite datasets, including SLP, 925-hPa geopotential and wind components (Z, U, V), and 700-hPa temperature data.

## Notes for Model Runs

This repository is intended to document and reproduce the analysis workflow used in the manuscript. It includes processed cyclone-track and precomputed composite datasets needed to reproduce the manuscript figures, together with scripts documenting the tracking, composite-analysis, and plotting workflows.

Some additional preprocessing scripts are included when they were needed for the analysis workflow. For example, the repository includes a script that derives mean sea level pressure from NeuralGCM output before cyclone tracking.

In R2, all forecast models and ERA5 reanalysis data are processed at a consistent 6-hourly temporal resolution for cyclone tracking and forecast evaluation.

For machine-learning model forecasts, this study directly uses established public model-running workflows and documentation:

- NeuralGCM: https://neuralgcm.readthedocs.io/en/latest/inference_demo.html
- AIFS: https://huggingface.co/ecmwf/aifs-ens-1.0/blob/main/run_AIFS_ENS_v1.ipynb
- FuXi: https://zenodo.org/records/15124541

ERA5 reanalysis data are available from the NCAR CISL Research Data Archive (RDA): https://gdex.ucar.edu/

IFS ensemble forecast data are accessible through the THORPEX Interactive Grand Global Ensemble archive (TIGGE): https://apps.ecmwf.int/datasets/data/tigge/

Raw model-output files are not archived in this repository because of their large data volume, even when restricted to the subset of variables and time steps used in the analysis. To run the forecast models, users should consult the sample code and documentation from each model developer. Users may also need to resolve file paths, environment settings, dependency installation, and input/output configurations for their own computing systems.

We link to the official model documentation rather than uploading separate model-running code here because the remaining implementation differences mainly involve system-dependent environment configuration, dependency installation, and input/output handling.