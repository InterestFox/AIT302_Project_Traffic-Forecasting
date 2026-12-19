# PORTAL raw inputs for Station 1047

All six files are included as original CSVs. The project reads them from this directory via config.py. Keep the headers, names, UTC offsets and file contents unchanged. Do not unzip another folder inside data/raw/.

Source: Portland State University, PORTAL Multimodal Data Set for Portland Oregon Region, FHWA test data set (2011). https://new.portal.its.pdx.edu/fhwa/

| Original archive | File | Role |
| --- | --- | --- |
| FreewayData.zip | freeway_loopdata.csv | 20-second lane observations. The pipeline selects nine detectors before cleaning. |
| FreewayData.zip | freeway_detectors.csv | Detector to lane and station mapping |
| FreewayData.zip | freeway_stations.csv | Station locations, highway IDs, mileposts and lane counts |
| FreewayData.zip | highways.csv | Highway names and directions |
| IncidentWeatherData.zip | pdx_weather.csv | KPDX weather matched to each forecast origin, up to three hours old |
| IncidentWeatherData.zip | incidents.csv | I-205 northbound incidents near the three stations |

Original downloads:

- https://new.portal.its.pdx.edu/static/files/fhwa/FreewayData.zip
- https://new.portal.its.pdx.edu/static/files/fhwa/IncidentWeatherData.zip

The large loop file is about 691 MB when extracted. Only the six inputs used in the project are bundled. The archive's pre-aggregated tables are unnecessary because this project builds its own interval counts.

From the directory containing main.py, install the project requirements and run:

    python preprocess.py --check

This rebuilds the four modelling tables from the six files, checks them against data/processed/ and writes diagnostics under results/preprocessing/. To replace the processed files deliberately, use python preprocess.py. See the top-level README for model commands.
