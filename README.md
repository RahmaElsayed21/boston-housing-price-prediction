# Boston Housing Price Prediction

Regression on the Boston housing dataset: predict the median value of a home (`MEDV`) from 13 neighbourhood and property features, and compare tree-based models.

## Dataset

506 rows, 13 features plus the target, loaded with `fetch_openml(name='boston', version=1)`, so no data file is needed. Features include crime rate (`CRIM`), average rooms (`RM`), lower-status population share (`LSTAT`), property tax (`TAX`) and pupil-teacher ratio (`PTRATIO`).

## What the notebook does

1. Loads the data and profiles it: shape, `describe()`, missing values (none), distribution of `MEDV`, correlation heatmap, boxplots for `CRIM`, `LSTAT` and `RM`.
2. Prepares features: `log1p` on the skewed `CRIM` and `ZN`, 80/20 train-test split (404 / 102 rows), `StandardScaler` fitted on the training set only.
3. Trains and compares Decision Tree, Random Forest and XGBoost regressors on RMSE, R² and MAE.
4. Tunes XGBoost with `RandomizedSearchCV` (5-fold, 10 candidates) over `n_estimators`, `learning_rate`, `max_depth`, `subsample` and `colsample_bytree`.
5. Explains the tuned model with gain-based feature importance and a SHAP summary plot.
6. Adds a prediction function and runs one sample row through the tuned model.
7. A bonus section adds an engineered feature and fits LightGBM.

## Results (from the notebook outputs)

Untuned models:

| Model | RMSE | R² | MAE |
|---|---|---|---|
| Decision Tree | 3.226 | 0.858 | 2.392 |
| Random Forest | 2.816 | 0.892 | 2.042 |
| XGBoost | 2.629 | 0.906 | 1.891 |

Tuned XGBoost, best parameters `n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.9, colsample_bytree=0.7`:

| Model | RMSE | R² | MAE |
|---|---|---|---|
| Tuned XGBoost | 2.588 | 0.909 | 1.839 |

The sample row in the deployment cell returns a predicted price of 26.40.

## One caveat on the bonus section

The bonus cell creates `PRICE_PER_ROOM = MEDV / RM`, which is built from the target. Any model trained with that column is leaking the answer, so its scores are not comparable to the models above. LightGBM's 1.680 RMSE and 0.962 R² in that section reflect the leak, not a better model. The honest comparison is the tuned XGBoost row.

## Tools

Python, pandas, NumPy, scikit-learn (DecisionTree, RandomForest, RandomizedSearchCV, StandardScaler, metrics), XGBoost, LightGBM, SHAP, Matplotlib, Seaborn.

## How to run

```
pip install pandas numpy scikit-learn xgboost lightgbm shap matplotlib seaborn
```

Then open `boston_housing_price_prediction.ipynb` and run all cells. The dataset downloads itself through scikit-learn's OpenML loader, so an internet connection is needed on the first run.
