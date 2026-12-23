# pgf-timeseries
Notebooks to generate figures for the paper: "Probability generating functions for epidemiological time series"

## Installation

The notebooks and scripts require two packages. Follow the installation
instructions in their repositories:

- [`epgf`](https://github.com/gstonge/epgf)
- [`epydemix`](https://github.com/epistorm/epydemix)

The figures also use `seaborn`.

## FluSight data

We use weekly influenza hospital admissions in the United States from the CDC
[FluSight Forecast Hub](https://github.com/cdcepi/FluSight-forecast-hub).
The file `dat/time-series_flusight_2026-05-04.csv` is an unmodified copy of
[`target-data/time-series.csv`](https://github.com/cdcepi/FluSight-forecast-hub/blob/9d1a5186b3918582c2d67f26326338589f65f56c/target-data/time-series.csv)
(commit `9d1a518`), downloaded on 2026-05-04. It is used to produce the
forecasts in Figures 5 and S5.
Redistributed under the MIT License (see `dat/LICENSE-FluSight`).
