# Beijing PM2.5 Forecasting

Predicting daily PM2.5 air pollution levels in Beijing using historical air quality and weather station data. The project covers the full pipeline from data cleaning and feature engineering to model comparison and a final weighted ensemble.

## Overview

PM2.5 (fine particulate matter) is a key air quality indicator, and forecasting it accurately supports public health warnings and pollution monitoring. This project builds a regression pipeline that predicts PM2.5 values for a test period based on historical station-level air quality and weather measurements.

## Data

The dataset consists of daily station-level records with:
- Pollutant measurements: `so2`, `no2`, `co`, `o3`, `pm10`
- Weather measurements: `temp`, `pres`, `dewp`, `rain`, `wspm`, `wd` (wind direction)
- A `station` identifier and `date`

> Note: raw data files (`data/train.csv`, `data/test.csv`) are not included in this repo. Add your own copies under a `data/` folder to run the notebook.

## Approach

1. **Data cleaning** — missing values in pollutant/weather columns are forward-filled per station, with median as a fallback. Wind direction (`wd`), a categorical field, is handled separately with mode as its fallback.
2. **Feature engineering**
   - Date-based features: month, day of year, day of week
   - Lag features per station: `pm25_lag1`, `pm25_lag7`, and a 3-day rolling mean
   - Circular encoding of wind direction into `sin`/`cos` components
   - Interaction terms: `co_x_wspm`, `rain_co`
3. **Train/validation split** — chronological (no shuffling) to avoid data leakage in time series data.
4. **Modeling** — baseline Linear Regression and Random Forest, followed by three gradient boosting models (XGBoost, CatBoost, LightGBM) evaluated with time series cross-validation (`TimeSeriesSplit`).
5. **Final ensemble** — a weighted average of XGBoost (45%), CatBoost (40%), and LightGBM (15%), with predictions clipped at 0 since negative PM2.5 values aren't physically meaningful.

## Results

Model performance was compared using validation MSE and 5-fold time series cross-validation MSE (see notebook output for exact scores). The final submission is produced by the weighted gradient boosting ensemble.

## Requirements

```
pandas
numpy
matplotlib
scikit-learn
xgboost
catboost
lightgbm
```

Install with:
```bash
pip install pandas numpy matplotlib scikit-learn xgboost catboost lightgbm
```

## Usage

1. Place `train.csv` and `test.csv` inside a `data/` folder in the project root.
2. Run `prognose_beijing_clean.ipynb` top to bottom.
3. The final predictions are saved to `submission.csv`.

## Project Structure

```
├── prognose_beijing_clean.ipynb   # Main notebook: cleaning, feature engineering, modeling
├── data/                          # (not included) train.csv, test.csv
└── submission.csv                 # Generated predictions
```

## Notes

This was completed as part of a university project (team project).
