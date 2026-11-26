# Rossmann Store Sales Prediction

Forecasting daily sales for 1,115 Rossmann drug stores in Germany, based on the [Kaggle Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) competition.

## Data

The data is not included in this repository. Download it from the [Kaggle competition page](https://www.kaggle.com/c/rossmann-store-sales/data) and place these files next to the notebook:

- `train.csv`: historical daily sales per store
- `test.csv`: store-days to predict
- `store.csv`: store metadata (type, assortment, competition, Promo2)
- `sample_submission.csv`: submission format

## What the notebook does

`store_sales.ipynb` walks through:

1. **Data preparation:** merges sales with store metadata, keeps only open days with positive sales, and fills missing competition and promotion fields.
2. **Exploratory analysis:** sales over time, by weekday and month, and by promotion, state and school holidays, store type and competition distance, plus correlations.
3. **Feature engineering:** date parts, encoded store/assortment/promo-interval types, competition and Promo2 duration features, and per-store historical sales averages. The target is `log1p(Sales)`.
4. **Validation:** time-based split, with the last ~6 weeks (from 2015-06-14) held out. Models are scored with RMSPE (root mean square percentage error), the competition metric.
5. **Modelling:** simple store-average baselines, Ridge regression, and LightGBM at several learning rates.
6. **Final model:** LightGBM retrained on all training data; closed stores are set to 0 sales and the result is written to `submission.csv`.

## Results (validation RMSPE, lower is better)

| Model | RMSPE |
|---|---|
| **LightGBM (lr=0.1)** | **0.1153** |
| LightGBM (lr=0.05) | 0.1212 |
| LightGBM (lr=0.01) | 0.1273 |
| Baseline: store × day-of-week × promo | 0.1419 |
| Ridge (alpha=0.1) | 0.1446 |
| Baseline: store × promo | 0.2002 |
| Baseline: store × day-of-week | 0.2200 |
| Baseline: store average | 0.2962 |

The same table is saved in `results_table.csv`.

## Getting started

```bash
python -m venv venv
venv\Scripts\activate        # Windows  (source venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
jupyter notebook store_sales.ipynb
```

Running the notebook end to end recreates the trained models (`*.joblib`) and `submission.csv`. These are not tracked in git.
