from build_nb import build
cells = [
('md', """# Codveda Data Analytics Internship — Level 2 (Intermediate)
**Tasks completed:** 1) Regression Analysis · 2) Time Series Analysis · 3) Clustering (K-Means)

| Task | Dataset |
|---|---|
| 1. Regression | `4__house_Prediction_Data_Set.csv` (Boston housing, 506 rows) |
| 2. Time series | `2__Stock_Prices_Data_Set.csv` (cleaned in Level 1) |
| 3. K-Means | `1__iris.csv` |
"""),
('code', """
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns, os
import warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
sns.set_theme(style='whitegrid')
DATA, PLOTS = '../data/', '../plots/level2/'
os.makedirs(PLOTS, exist_ok=True)
def save(name): plt.tight_layout(); plt.savefig(PLOTS+name, dpi=150, bbox_inches='tight'); plt.show()
"""),
('md', "# Task 1 — Regression Analysis (House Prices)\nThe file has **no header row** and is whitespace-separated, so we supply the standard Boston Housing column names."),
('code', """
cols = ['CRIM','ZN','INDUS','CHAS','NOX','RM','AGE','DIS','RAD','TAX','PTRATIO','B','LSTAT','MEDV']
house = pd.read_csv(DATA+'4__house_Prediction_Data_Set.csv', header=None, sep=r'\\s+', names=cols)
print(house.shape, '| missing:', int(house.isna().sum().sum()))
house[['RM','LSTAT','MEDV']].corrwith(house['MEDV']).round(3)
"""),
('md', "**Target** = `MEDV` (median home value, $1000s). Correlations show `RM` (rooms, +) and `LSTAT` (% lower-status population, −) are the strongest single predictors. We fit a **simple linear regression** with `RM`, then compare with `LSTAT` and a multiple regression."),
('code', """
def fit_eval(features, label):
    X, y = house[features], house['MEDV']
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    m = LinearRegression().fit(Xtr, ytr)
    p = m.predict(Xte)
    return dict(model=label, R2_test=r2_score(yte, p), MSE=mean_squared_error(yte, p),
                RMSE=np.sqrt(mean_squared_error(yte, p)), MAE=mean_absolute_error(yte, p),
                R2_train=m.score(Xtr, ytr)), m, (Xte, yte, p)

res_rm, m_rm, (Xte, yte, pred) = fit_eval(['RM'], 'Simple: RM')
res_ls, m_ls, _ = fit_eval(['LSTAT'], 'Simple: LSTAT')
# 'B' is excluded: it is a race-derived variable that is considered unethical to use in modelling
multi = [c for c in cols if c not in ('MEDV','B')]
res_mu, m_mu, _ = fit_eval(multi, 'Multiple: 12 features')
pd.DataFrame([res_rm, res_ls, res_mu]).set_index('model').round(3)
"""),
('code', """
print(f'Simple regression (RM):  MEDV = {m_rm.intercept_:.2f} + {m_rm.coef_[0]:.2f} × RM')
print(f'Simple regression (LSTAT): MEDV = {m_ls.intercept_:.2f} + {m_ls.coef_[0]:.2f} × LSTAT')
coefs = pd.Series(m_mu.coef_, index=multi).sort_values()
print('\\nMultiple regression coefficients (unscaled):'); print(coefs.round(3).to_string())
"""),
('code', """
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
Xall = house[['RM']]
ax[0].scatter(house['RM'], house['MEDV'], alpha=.4, s=22, label='Houses')
xs = np.linspace(house.RM.min(), house.RM.max(), 100)
ax[0].plot(xs, m_rm.predict(pd.DataFrame({'RM':xs})), color='crimson', lw=2, label='Fitted line')
ax[0].set(xlabel='Average rooms (RM)', ylabel='MEDV ($1000s)', title='Simple linear regression: MEDV ~ RM'); ax[0].legend()
resid = yte - pred
ax[1].scatter(pred, resid, alpha=.6); ax[1].axhline(0, color='crimson', ls='--')
ax[1].set(xlabel='Predicted MEDV', ylabel='Residual', title='Residuals on the test set')
save('regression_rm.png')

# actual vs predicted for the multiple model
_, _, (Xte2, yte2, p2) = fit_eval(multi, 'm')
plt.figure(figsize=(6,6))
plt.scatter(yte2, p2, alpha=.6); lim=[yte2.min(), yte2.max()]; plt.plot(lim, lim, 'r--', label='Perfect prediction')
plt.xlabel('Actual MEDV'); plt.ylabel('Predicted MEDV'); plt.title('Multiple regression — actual vs predicted'); plt.legend()
save('regression_actual_vs_pred.png')
"""),
('md', """### Interpretation
* **RM coefficient ≈ +9:** each extra room is associated with about **$9,000 higher** median home value (values are in $1000s). The intercept is negative and has no direct meaning (no house has 0 rooms).
* **LSTAT coefficient ≈ −1:** each extra percentage point of lower-status population is associated with about **$1,000 lower** value.
* On unseen data a single predictor explains only about **37% (RM)** to **54% (LSTAT)** of the variance (test R²); using all 12 features lifts this to about **69%**, with a typical error (RMSE) of roughly **$4,800**. RM overfits slightly (train R² 0.51 vs test 0.37), partly due to the small test set (102 rows).
* The residuals are not evenly scattered: errors are larger and mostly positive for expensive homes (the fitted line under-predicts them), many homes sit at the capped value of MEDV = 50 in the left plot, and the line predicts a negative price for very small homes. The relationship is therefore only roughly linear and a non-linear model would likely do better. *Association ≠ causation.*
"""),
('md', "# Task 2 — Time Series Analysis (Stock Prices)\nWe analyse **AAPL**'s daily closing price (2014–2017, ~1,000 trading days)."),
('code', """
s = pd.read_csv(DATA+'stocks_clean.csv', parse_dates=['date'])
aapl = s[s.symbol=='AAPL'].set_index('date').sort_index()
close = aapl['close']
print(len(close), close.index.min().date(), 'to', close.index.max().date())

fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={'height_ratios':[3,1]})
ax[0].plot(close, lw=1.2); ax[0].set_title('AAPL — daily closing price'); ax[0].set_ylabel('Price ($)')
ax[1].bar(aapl.index, aapl.volume/1e6, width=1.0, color='grey'); ax[1].set_ylabel('Volume (M)')
save('ts_aapl_price.png')
"""),
('code', """
# Stationarity check (ADF): a p-value > 0.05 means we cannot reject a unit root => trending, non-stationary
for name, x in [('Close price', close), ('Daily returns', close.pct_change().dropna())]:
    stat, p, *_ = adfuller(x)
    print(f'{name:14s} ADF statistic = {stat:7.3f}   p-value = {p:.4f}   ->', 'stationary' if p<0.05 else 'NON-stationary')
"""),
('code', """
# Trading days have no weekend rows, so we use a ~252-trading-day year as the seasonal period
dec = seasonal_decompose(close, model='multiplicative', period=252)
fig = dec.plot(); fig.set_size_inches(12, 9); fig.suptitle('AAPL — multiplicative decomposition (period = 252 trading days)', y=1.01)
save('ts_decomposition_daily.png')

# Cleaner view of seasonality: monthly average prices, period = 12 months
monthly = close.resample('ME').mean()
dec_m = seasonal_decompose(monthly, model='additive', period=12)
fig = dec_m.plot(); fig.set_size_inches(12, 9); fig.suptitle('AAPL — monthly average price, additive decomposition (period = 12)', y=1.01)
save('ts_decomposition_monthly.png')
print('Seasonal component by month ($):'); print(dec_m.seasonal.iloc[:12].round(2).to_string())
"""),
('code', """
ma = pd.DataFrame({'Close': close,
                   'MA 20 (≈1 month)':  close.rolling(20).mean(),
                   'MA 50':  close.rolling(50).mean(),
                   'MA 200 (≈1 year)': close.rolling(200).mean()})
ax = ma.plot(figsize=(12,5.5), lw=1.3, color=['lightgrey','tab:blue','tab:orange','tab:red'])
ax.set(title='AAPL — moving-average smoothing', xlabel='Date', ylabel='Price ($)'); ax.legend(title='Series')
save('ts_moving_averages.png')
"""),
('md', """### Findings
* AAPL shows a clear **upward trend** overall (about $71 at its low in Jan 2014 to about $176 in Dec 2017), but it was largely flat through 2015–2016 (year-end closes ≈ $110, $105, $116) before a strong rally in 2017 (≈ $169). The ADF test confirms the raw price is **non-stationary** while daily returns are stationary.
* The **seasonal component is small** relative to the trend (the multiplicative seasonal index ranges only from about 0.93 to 1.06) — with only ~4 years of data, seasonality estimates are weak and should not be over-interpreted.
* Longer moving averages (50/200-day) smooth out noise and make the trend obvious; the 20-day MA tracks turning points faster but is noisier.
"""),
('md', "# Task 3 — Clustering Analysis (K-Means on Iris)"),
('code', """
iris = pd.read_csv(DATA+'1__iris.csv')
feats = ['sepal_length','sepal_width','petal_length','petal_width']
X = StandardScaler().fit_transform(iris[feats])        # K-Means is distance-based -> standardise first

ks = range(1, 11)
inertia = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).inertia_ for k in ks]
sil = {k: silhouette_score(X, KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)) for k in range(2, 11)}

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(list(ks), inertia, 'o-'); ax[0].axvline(3, color='crimson', ls='--', label='k = 3')
ax[0].set(xlabel='Number of clusters (k)', ylabel='Inertia (WCSS)', title='Elbow method'); ax[0].legend()
ax[1].plot(list(sil), list(sil.values()), 's-', color='tab:green')
ax[1].set(xlabel='Number of clusters (k)', ylabel='Silhouette score', title='Silhouette analysis')
save('kmeans_elbow_silhouette.png')
print({k: round(v,3) for k,v in sil.items()})
"""),
('code', """
km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
iris['cluster'] = km.labels_
print('Silhouette (k=3):', round(silhouette_score(X, km.labels_), 3))
print('Adjusted Rand Index vs true species:', round(adjusted_rand_score(iris.species, km.labels_), 3))
pd.crosstab(iris.species, iris.cluster)
"""),
('code', """
pca = PCA(n_components=2).fit(X); Z = pca.transform(X); C = pca.transform(km.cluster_centers_)
fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
sns.scatterplot(x=iris.petal_length, y=iris.petal_width, hue=iris.cluster, palette='Set1', s=60, ax=ax[0])
cc = StandardScaler().fit(iris[feats]).inverse_transform(km.cluster_centers_)
ax[0].scatter(cc[:,2], cc[:,3], marker='X', s=250, c='black', label='Centroids')
ax[0].set(xlabel='Petal length (cm)', ylabel='Petal width (cm)', title='K-Means clusters (k=3) — petal features'); ax[0].legend(title='Cluster')
sns.scatterplot(x=Z[:,0], y=Z[:,1], hue=iris.cluster, palette='Set1', s=60, ax=ax[1])
ax[1].scatter(C[:,0], C[:,1], marker='X', s=250, c='black')
ax[1].set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.0%} variance)', ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.0%} variance)', title='Clusters in PCA space')
save('kmeans_clusters.png')
"""),
('md', """### Findings
* The elbow bends at **k = 3**, matching the three iris species. (Silhouette alone slightly prefers k = 2 because setosa is so well separated from the other two species — a good reminder to use more than one criterion.)
* With k = 3 the clusters line up closely with the true species (see the crosstab / ARI): setosa is recovered perfectly, while a few versicolor/virginica flowers are mixed because those species overlap.
* ✅ **Level 2 complete.**
"""),
]
build('notebooks/Level2_Intermediate.ipynb', cells)
