from build_nb import build
cells = [
('md', """# Codveda Data Analytics Internship — Level 1 (Basic)
**Tasks completed:** 1) Data Cleaning & Preprocessing · 2) Exploratory Data Analysis · 3) Basic Data Visualization

| Task | Dataset |
|---|---|
| 1. Cleaning | `3__Sentiment_dataset.csv` (messy text/whitespace/duplicates) and `2__Stock_Prices_Data_Set.csv` (missing values) |
| 2. EDA | `1__iris.csv` |
| 3. Visualization | `2__Stock_Prices_Data_Set.csv`, `1__iris.csv`, `4__house_Prediction_Data_Set.csv` |
"""),
('code', """
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns, os
import warnings; warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid', context='notebook')
DATA, PLOTS = '../data/', '../plots/level1/'
os.makedirs(PLOTS, exist_ok=True)
def save(name): plt.tight_layout(); plt.savefig(PLOTS+name, dpi=150, bbox_inches='tight'); plt.show()
"""),
('md', "# Task 1 — Data Cleaning and Preprocessing\n## 1A. Sentiment dataset (duplicates, stray whitespace, inconsistent formats)"),
('code', """
raw = pd.read_csv(DATA+'3__Sentiment_dataset.csv')
print('Shape:', raw.shape)
raw.head(3)
"""),
('code', """
print(raw.dtypes, '\\n')
print('Missing values per column:\\n', raw.isna().sum().to_string())
print('\\nExact duplicate rows (ignoring index columns):',
      raw.drop(columns=['Unnamed: 0.1','Unnamed: 0']).duplicated().sum())
# Evidence of inconsistent formats: padding spaces in every text column
for c in ['Text','Sentiment','Platform','Country','Hashtags']:
    print(f'{c:10s} -> {raw[c].str.len().sub(raw[c].str.strip().str.len()).gt(0).sum()} values with leading/trailing spaces')
"""),
('code', """
df = raw.copy()

# 1. Drop the two leftover index columns from a previous export
df = df.drop(columns=['Unnamed: 0.1', 'Unnamed: 0'])

# 2. Standardise text: strip whitespace and collapse repeated internal spaces
text_cols = ['Text','Sentiment','User','Platform','Hashtags','Country']
for c in text_cols:
    df[c] = df[c].str.strip().str.replace(r'\\s+', ' ', regex=True)

# 3. Standardise categorical values (consistent title case for labels / platforms)
df['Sentiment'] = df['Sentiment'].str.title().str.replace("'S", "'s", regex=False)   # title() turns Nature's into Nature'S
df['Platform']  = df['Platform'].str.title()

# 4. Parse dates; keep calendar columns consistent with the timestamp
df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
assert df['Timestamp'].notna().all()
assert (df['Timestamp'].dt.year == df['Year']).all() and (df['Timestamp'].dt.hour == df['Hour']).all()

# 5. Hashtags -> clean list, plus a count feature
df['Hashtags'] = df['Hashtags'].str.split(' ').apply(lambda L: [h for h in L if h])
df['Hashtag_Count'] = df['Hashtags'].str.len()

# 6. Numeric columns: Retweets/Likes are whole numbers
df[['Retweets','Likes']] = df[['Retweets','Likes']].astype(int)

# 7. Remove duplicates (after cleaning, more duplicates become visible)
before = len(df)
df = df.drop_duplicates(subset=['Text','User','Timestamp','Platform']).reset_index(drop=True)
print(f'Removed {before-len(df)} duplicate rows -> {len(df)} rows remain')
df.head(3)
"""),
('code', """
print('Missing values after cleaning:', int(df.isna().sum().sum()))
df['Hashtags'] = df['Hashtags'].apply(' '.join)   # store as plain text so the CSV round-trips cleanly
df.to_csv(DATA+'sentiment_clean.csv', index=False)
df.dtypes
"""),
('md', "## 1B. Stock prices dataset (missing values)"),
('code', """
stocks = pd.read_csv(DATA+'2__Stock_Prices_Data_Set.csv')
print('Shape:', stocks.shape, '| symbols:', stocks.symbol.nunique())
print('\\nMissing values:\\n', stocks.isna().sum().to_string())
print('\\nDuplicate rows:', stocks.duplicated().sum(), '| duplicate (symbol,date):', stocks.duplicated(['symbol','date']).sum())
stocks[stocks[['open','high','low']].isna().any(axis=1)].head(6)
"""),
('md', """**Strategy.** Only 27 of ~497k rows are affected (<0.01%), so we *impute* instead of dropping (dropping would leave gaps in a daily series).
`close` and `volume` are always present, so a missing `open`/`high`/`low` is filled with that day's `close` (the best available same-day price), then we enforce the OHLC rule `low ≤ open, close ≤ high`."""),
('code', """
s = stocks.copy()
s['date'] = pd.to_datetime(s['date'])                      # standardise date format
s['symbol'] = s['symbol'].str.strip().str.upper()
s = s.sort_values(['symbol','date']).reset_index(drop=True)

for c in ['open','high','low']:
    s[c] = s[c].fillna(s['close'])
s['high'] = s[['high','open','close']].max(axis=1)         # repair OHLC consistency
s['low']  = s[['low','open','close']].min(axis=1)

print('Missing after imputation:', int(s.isna().sum().sum()))
print('Non-positive prices:', int((s[['open','high','low','close']]<=0).sum().sum()),
      '| zero-volume rows:', int((s.volume==0).sum()))
s.to_csv(DATA+'stocks_clean.csv', index=False)
s.describe().T[['count','mean','std','min','max']]
"""),
('md', "# Task 2 — Exploratory Data Analysis (Iris)"),
('code', """
iris = pd.read_csv(DATA+'1__iris.csv')
print(iris.shape, '| missing:', int(iris.isna().sum().sum()), '| duplicate rows:', iris.duplicated().sum())
iris = iris.drop_duplicates().reset_index(drop=True)
print('After removing duplicates:', iris.shape)
iris.info()
"""),
('code', """
num = iris.select_dtypes('number')
summary = pd.DataFrame({'mean':num.mean(), 'median':num.median(), 'mode':num.mode().iloc[0],
                        'std':num.std(), 'min':num.min(), 'max':num.max()}).round(3)
summary
"""),
('code', """
iris.groupby('species')[num.columns.tolist()].agg(['mean','median','std']).round(2).T
"""),
('code', """
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, col in zip(axes.ravel(), num.columns):
    sns.histplot(data=iris, x=col, hue='species', kde=True, bins=20, ax=ax, palette='Set2')
    ax.set_title(f'Distribution of {col.replace("_"," ")}')
fig.suptitle('Iris — feature distributions by species', y=1.02, fontsize=14)
save('iris_histograms.png')
"""),
('code', """
fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
for ax, col in zip(axes, num.columns):
    sns.boxplot(data=iris, x='species', y=col, ax=ax, palette='Set2')
    ax.set_title(col.replace('_',' ')); ax.set_xlabel('')
fig.suptitle('Iris — boxplots by species (dots = outliers)', y=1.03, fontsize=14)
save('iris_boxplots.png')
"""),
('code', """
sns.pairplot(iris, hue='species', palette='Set2', corner=True, height=2.3)
plt.suptitle('Iris — pairwise scatter plots', y=1.02)
plt.savefig(PLOTS+'iris_pairplot.png', dpi=150, bbox_inches='tight'); plt.show()
"""),
('code', """
corr = num.corr().round(2)
plt.figure(figsize=(6.5,5))
sns.heatmap(corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1, square=True)
plt.title('Iris — correlation matrix')
save('iris_correlation.png')
corr
"""),
('md', """### EDA findings
* **No missing values**; 3 exact duplicate rows were removed (147 rows remain).
* **Petal length and petal width are almost perfectly correlated (r ≈ 0.96)**, and both correlate strongly with sepal length (≈ 0.87 / 0.82).
* **Sepal width is the odd one out** — weakly *negatively* correlated with the other three features.
* **Setosa is cleanly separable**: its petal measurements barely overlap with the other species. Versicolor and virginica overlap slightly, mostly on sepal measurements.
* Boxplots show only a handful of mild outliers (mostly sepal width), so no outlier removal is needed.
"""),
('md', "# Task 3 — Basic Data Visualization\nBar, line and scatter plots with custom titles/labels/legends, exported as PNGs in `plots/level1/`."),
('code', """
s = pd.read_csv(DATA+'stocks_clean.csv', parse_dates=['date'])
top = s.groupby('symbol')['volume'].mean().nlargest(10).sort_values()

plt.figure(figsize=(8,5))
ax = top.div(1e6).plot.barh(color=sns.color_palette('viridis', 10))
ax.set_title('Top 10 stocks by average daily trading volume (2014–2017)')
ax.set_xlabel('Average daily volume (millions of shares)'); ax.set_ylabel('Ticker')
for i,v in enumerate(top.div(1e6)): ax.text(v+0.3, i, f'{v:.1f}M', va='center', fontsize=9)
save('bar_top_volume.png')
"""),
('code', """
picks = ['AAPL','MSFT','AMZN','GOOGL']
plt.figure(figsize=(11,5))
for t in picks:
    d = s[s.symbol==t].set_index('date')['close']
    plt.plot(d.index, d / d.iloc[0] * 100, label=t, lw=1.6)
plt.axhline(100, color='grey', ls='--', lw=0.8)
plt.title('Growth of $100 invested in four large tech stocks (rebased to 100)')
plt.xlabel('Date'); plt.ylabel('Rebased closing price'); plt.legend(title='Ticker')
save('line_tech_growth.png')
"""),
('code', """
plt.figure(figsize=(7.5,5.5))
sns.scatterplot(data=iris, x='petal_length', y='petal_width', hue='species', style='species', s=70, palette='Set2')
plt.title('Iris — petal length vs petal width')
plt.xlabel('Petal length (cm)'); plt.ylabel('Petal width (cm)'); plt.legend(title='Species')
save('scatter_iris_petals.png')
"""),
('code', """
cols = ['CRIM','ZN','INDUS','CHAS','NOX','RM','AGE','DIS','RAD','TAX','PTRATIO','B','LSTAT','MEDV']
house = pd.read_csv(DATA+'4__house_Prediction_Data_Set.csv', header=None, sep=r'\\s+', names=cols)
plt.figure(figsize=(7.5,5.5))
sns.regplot(data=house, x='RM', y='MEDV', scatter_kws={'alpha':.5,'s':25}, line_kws={'color':'crimson'})
plt.title('House value vs average number of rooms')
plt.xlabel('Average rooms per dwelling (RM)'); plt.ylabel('Median home value ($1000s, MEDV)')
save('scatter_house_rooms.png')
"""),
('md', "All plots are saved in `plots/level1/`. ✅ **Level 1 complete.**"),
]
build('notebooks/Level1_Basic.ipynb', cells)
