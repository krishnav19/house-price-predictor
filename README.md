[![CI](https://github.com/krishnav19/house-price-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnav19/house-price-predictor/actions)

# House price predictor
Download train.csv from https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data . Install dependencies with pip install -r requirements.txt and run python train.py train.csv. The pipeline fits preprocessing only on training data, reports held-out MAE and R², saves residuals and a fitted model. TotalSF combines basement and floor areas. Results have not yet been measured. AI-assisted implementation pending review.

## Tests
See GitHub Actions for actual test results. Real-data metrics remain unverified where applicable.
