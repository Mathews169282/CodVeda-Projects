# Codveda Data Analytics Internship — Projects

Python notebooks for the Codveda Technology Data Analytics internship, one file per level.

| Level | Notebook | Tasks | Dataset(s) |
|---|---|---|---|
| 1 – Basic | `notebooks/Level1_Basic.ipynb` | Data cleaning · EDA · Basic visualization | Sentiment, Stock prices, Iris, House prices |
| 2 – Intermediate | `notebooks/Level2_Intermediate.ipynb` | Linear regression · Time series · K-Means | House prices, Stock prices (AAPL), Iris |
| 3 – Advanced | `notebooks/Level3_Advanced.ipynb` | Churn classification · NLP sentiment analysis | Churn (80/20), Sentiment |

## Headline results
* **Cleaning:** 23 duplicate posts and stray whitespace removed from the sentiment data; 27 missing OHLC prices imputed in 497k stock rows.
* **EDA (Iris):** petal length/width correlate at r = 0.96; setosa is cleanly separable.
* **Regression (Boston housing):** one predictor explains 37% (RM) to 54% (LSTAT) of test variance; all features give R² = 0.69.
* **Time series (AAPL):** non-stationary upward trend (ADF p = 0.88), weak seasonality; moving averages plotted.
* **K-Means (Iris):** elbow at k = 3; setosa recovered perfectly, ARI = 0.62.
* **Churn:** tuned Random Forest — precision 0.82, recall 0.75, F1 0.78, ROC-AUC 0.93 on the held-out test file.
* **NLP:** VADER agrees with mapped labels 77% of the time (majority baseline 59%); TextBlob 48%.

## Run it
```bash
pip install -r requirements.txt
cd notebooks && jupyter notebook
```
Notebooks read from `data/` and save figures to `plots/levelN/`. Run Level 1 first (it writes the cleaned CSVs used by later levels).

## Notes
* Level 3 Task 2 (Power BI / Tableau dashboard) is not included here.
* The `B` column of the Boston housing data is excluded from the multiple regression because it is a race-derived variable.
* The sentiment labels contain ~190 emotions; they are mapped to Positive/Negative/Neutral with an explicit dictionary in the Level 3 notebook (a judgement call).
