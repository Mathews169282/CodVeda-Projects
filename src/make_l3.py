from build_nb import build
NEG = """despair grief loneliness sad embarrassed frustration regret numbness melancholy hate bad disgust bitterness frustrated betrayal negative boredom overwhelmed desolation bitter shame jealousy resentment fearful jealous devastated envious dismissive heartbreak anger fear sadness disappointed anxiety intimidation helplessness envy yearning apprehensive isolation disappointment sorrow loss suffering emotionalstorm lostlove exhaustion darkness desperation ruins heartache solitude obstacle pressure miscalculation challenge confusion""".split()
NEU = """neutral curiosity indifference ambivalence acceptance nostalgia surprise reflection contemplation pensive bittersweet intrigue suspense anticipation emotion exploration journey mindfulness arousal innerjourney immersion""".split() + [
    'renewed effort', 'envisioning history', 'whispers of the past']
cells = [
('md', """# Codveda Data Analytics Internship — Level 3 (Advanced)
**Tasks completed:** 1) Predictive Modeling (Classification — customer churn) · 3) NLP Sentiment Analysis

Task 2 (Power BI / Tableau dashboard) requires desktop BI software and is delivered separately.

| Task | Dataset |
|---|---|
| 1. Churn classification | `churn-bigml-80.csv` (train) and `churn-bigml-20.csv` (test) |
| 3. Sentiment analysis | `sentiment_clean.csv` (the cleaned version of `3__Sentiment_dataset.csv` from Level 1) |
"""),
('code', """
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns, os, re, time
import warnings; warnings.filterwarnings('ignore')
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay, roc_curve, classification_report)
sns.set_theme(style='whitegrid')
DATA, PLOTS = '../data/', '../plots/level3/'
os.makedirs(PLOTS, exist_ok=True)
def save(name): plt.tight_layout(); plt.savefig(PLOTS+name, dpi=150, bbox_inches='tight'); plt.show()
RS = 42
"""),
('md', "# Task 1 — Predictive Modeling (Classification): will a customer churn?"),
('code', """
train = pd.read_csv(DATA+'churn-bigml-80.csv'); test = pd.read_csv(DATA+'churn-bigml-20.csv')
print('train', train.shape, '| test', test.shape, '| missing:', int(train.isna().sum().sum()+test.isna().sum().sum()),
      '| duplicates:', train.duplicated().sum())
print('\\nChurn rate  train: {:.1%}   test: {:.1%}'.format(train.Churn.mean(), test.Churn.mean()))
print('Baseline accuracy of always predicting "no churn": {:.1%}  <- accuracy alone is misleading here'.format(1-test.Churn.mean()))
train.head(3)
"""),
('code', """
# Pairs like 'Total day minutes' / 'Total day charge' are perfectly collinear (charge = rate x minutes)
pairs = [('Total day minutes','Total day charge'),('Total eve minutes','Total eve charge'),
         ('Total night minutes','Total night charge'),('Total intl minutes','Total intl charge')]
for a,b in pairs: print(f'corr({a}, {b}) = {train[a].corr(train[b]):.4f}')

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
sns.barplot(data=train, x='International plan', y=train.Churn.astype(int), ax=ax[0], palette='Set2'); ax[0].set_title('Churn rate by international plan'); ax[0].set_ylabel('Churn rate')
sns.barplot(data=train, x='Customer service calls', y=train.Churn.astype(int), ax=ax[1], color='tab:blue'); ax[1].set_title('Churn rate by # customer service calls'); ax[1].set_ylabel('Churn rate')
sns.boxplot(data=train, x='Churn', y='Total day minutes', ax=ax[2], palette='Set2'); ax[2].set_title('Daytime minutes: churned vs retained')
save('churn_eda.png')
"""),
('md', "### Preprocessing\n* Drop the four `charge` columns (redundant with minutes) and `State` is one-hot encoded together with `Area code`.\n* `International plan` / `Voice mail plan` → 0/1; numeric features are standardised.\n* Everything is in a scikit-learn `Pipeline` so scaling/encoding is **fit on training folds only** (no leakage during cross-validation).\n* The data is imbalanced (≈14% churn), so models use `class_weight='balanced'` and tuning optimises **F1**, not accuracy."),
('code', """
drop = [b for _,b in pairs]
def prep(df):
    d = df.drop(columns=drop).copy()
    for c in ['International plan','Voice mail plan']: d[c] = d[c].map({'Yes':1,'No':0})
    d['Area code'] = d['Area code'].astype(str)
    y = d.pop('Churn').astype(int)
    return d, y
Xtr, ytr = prep(train); Xte, yte = prep(test)
cat = ['State','Area code']; num = [c for c in Xtr.columns if c not in cat]
pre = ColumnTransformer([('num', StandardScaler(), num),
                         ('cat', OneHotEncoder(handle_unknown='ignore'), cat)])
print(Xtr.shape, Xte.shape)
"""),
('code', """
models = {
 'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced', random_state=RS),
 'Decision Tree':       DecisionTreeClassifier(class_weight='balanced', random_state=RS),
 'Random Forest':       RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=RS, n_jobs=-1),
}
def metrics(name, pipe):
    p = pipe.predict(Xte); pr = pipe.predict_proba(Xte)[:,1]
    return dict(Model=name, Accuracy=accuracy_score(yte,p), Precision=precision_score(yte,p),
                Recall=recall_score(yte,p), F1=f1_score(yte,p), ROC_AUC=roc_auc_score(yte,pr))
base_rows, base_pipes = [], {}
for n, m in models.items():
    pipe = Pipeline([('pre', pre), ('clf', m)]).fit(Xtr, ytr)
    base_pipes[n] = pipe; base_rows.append(metrics(n+' (default)', pipe))
baseline = pd.DataFrame(base_rows).set_index('Model').round(3); baseline
"""),
('md', "### Hyperparameter tuning with Grid Search (5-fold stratified CV, scoring = F1)"),
('code', """
grids = {
 'Logistic Regression': {'clf__C':[0.01,0.1,1,10,100], 'clf__penalty':['l2']},
 'Decision Tree': {'clf__max_depth':[3,5,7,10,None], 'clf__min_samples_leaf':[1,5,10,20], 'clf__criterion':['gini','entropy']},
 'Random Forest': {'clf__n_estimators':[150,300], 'clf__max_depth':[10,None], 'clf__min_samples_leaf':[1,3,5]},
}
cv = StratifiedKFold(5, shuffle=True, random_state=RS)
tuned, rows, cv_f1 = {}, [], {}
for n, m in models.items():
    t0 = time.time()
    gs = GridSearchCV(Pipeline([('pre', pre), ('clf', m)]), grids[n], scoring='f1', cv=cv, n_jobs=-1).fit(Xtr, ytr)
    tuned[n] = gs.best_estimator_; cv_f1[n] = gs.best_score_
    print(f'{n:20s} best CV F1 = {gs.best_score_:.3f}  params = { {k.split("__")[1]:v for k,v in gs.best_params_.items()} }  ({time.time()-t0:.0f}s)')
    rows.append(metrics(n+' (tuned)', gs.best_estimator_))
tuned_df = pd.DataFrame(rows).set_index('Model').round(3)
results = pd.concat([baseline, tuned_df]); results
"""),
('code', """
ax = results[['Accuracy','Precision','Recall','F1']].plot.bar(figsize=(12,5.5), width=.8, colormap='viridis')
ax.set_title('Churn models — test-set performance (default vs tuned)'); ax.set_ylabel('Score'); ax.set_ylim(0,1.05)
ax.legend(loc='lower right', ncol=4); plt.xticks(rotation=30, ha='right')
save('churn_model_comparison.png')
"""),
('code', """
best_name = max(cv_f1, key=cv_f1.get)   # choose by cross-validated F1 on the TRAIN data (not by test score)
best = tuned[best_name]; print('Best model by cross-validated F1:', best_name)
pred = best.predict(Xte)
print(classification_report(yte, pred, target_names=['Retained','Churned'], digits=3))

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ConfusionMatrixDisplay(confusion_matrix(yte, pred), display_labels=['Retained','Churned']).plot(ax=ax[0], cmap='Blues', colorbar=False)
ax[0].set_title(f'Confusion matrix — {best_name} (tuned)')
for n, m in tuned.items():
    fpr, tpr, _ = roc_curve(yte, m.predict_proba(Xte)[:,1]); ax[1].plot(fpr, tpr, label=f'{n} (AUC={roc_auc_score(yte, m.predict_proba(Xte)[:,1]):.3f})')
ax[1].plot([0,1],[0,1],'k--', lw=.8); ax[1].set(xlabel='False positive rate', ylabel='True positive rate', title='ROC curves (tuned models)'); ax[1].legend()
save('churn_confusion_roc.png')
"""),
('code', """
# Which features drive churn? (Random Forest importances; for the final pipeline names come from the preprocessor)
rf = tuned['Random Forest']
names = rf.named_steps['pre'].get_feature_names_out()
imp = pd.Series(rf.named_steps['clf'].feature_importances_, index=[n.split('__')[1] for n in names])
imp = imp.groupby(lambda n: 'State' if n.startswith('State_') else ('Area code' if n.startswith('Area code_') else n)).sum().nlargest(10).sort_values()
imp.plot.barh(figsize=(8,5), color='tab:blue'); plt.title('Top 10 drivers of churn (Random Forest importance)'); plt.xlabel('Importance (State/Area code summed over dummies)')
save('churn_feature_importance.png')
imp.sort_values(ascending=False).round(3)
"""),
('md', """### Findings — churn
* **Accuracy is misleading:** always predicting "no churn" is already 85.8% accurate, so we focus on precision, recall and F1 for the churn class.
* **Tree-based models clearly beat Logistic Regression** (test F1 ≈ 0.78–0.80 vs ≈ 0.49). With balanced class weights, logistic regression catches many churners (recall ≈ 0.76) but raises many false alarms (precision ≈ 0.36), which suggests the churn pattern is non-linear.
* **Tuned Random Forest** had the best cross-validated F1 (0.79) and the best ROC-AUC (≈ 0.93) on the test set: precision ≈ 0.82, recall ≈ 0.75, F1 ≈ 0.78. The tuned Decision Tree scored slightly higher on test F1 (≈ 0.80), but that gap is within what a 95-churner test set can produce by chance, and its AUC (≈ 0.86) is lower.
* **Main churn drivers:** total daytime minutes, number of customer service calls, state, having an international plan, and evening/international minutes. Customers with many service calls or an international plan churn far more often (see the EDA chart), suggesting retention outreach should target these groups.
* Caveat: the test set contains only 95 churners, so metrics have wide uncertainty; the threshold could also be tuned to trade precision for recall depending on the cost of a lost customer versus a retention offer.
"""),
('md', "# Task 3 — NLP: Sentiment Analysis"),
('md', """The dataset's `Sentiment` column contains **~190 distinct emotion labels** (Joy, Despair, Curiosity…), not just positive/negative/neutral. To compare with the task's 3-class goal we map each label to **Positive / Negative / Neutral** with an explicit, editable dictionary (borderline emotions such as *Nostalgia*, *Surprise*, *Curiosity* or *Acceptance* are treated as Neutral; this is a judgement call)."""),
('code', """
NEG = set(%r)
NEU = set(%r)
def to_polarity(label):
    k = re.sub(r'[^a-z ]', '', label.lower()).strip()
    compact = k.replace(' ', '')
    if k in NEG or compact in NEG:
        return 'Negative'
    return 'Neutral' if (k in NEU or compact in NEU) else 'Positive'

df = pd.read_csv(DATA+'sentiment_clean.csv', parse_dates=['Timestamp'])
df['Label'] = df['Sentiment'].apply(to_polarity)
print(df.shape); print(df['Label'].value_counts())
df[['Text','Sentiment','Label']].sample(6, random_state=1)
""" % (NEG, NEU)),
('md', "### Text preprocessing: lower-casing, tokenization, stopword removal, lemmatization (nltk)"),
('code', """
import nltk
for p in ['punkt','punkt_tab','stopwords','wordnet','omw-1.4','vader_lexicon']: nltk.download(p, quiet=True)
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
stop = set(stopwords.words('english')) | {'amp','im','ive'}
lem, stem = WordNetLemmatizer(), PorterStemmer()

def preprocess(text):
    text = re.sub(r'http\\S+|@\\w+|#', ' ', text.lower())           # urls, mentions, hash signs
    text = re.sub(r'[^a-z\\s]', ' ', text)                           # punctuation, digits, emojis
    toks = [t for t in word_tokenize(text) if t not in stop and len(t) > 2]
    return [lem.lemmatize(t) for t in toks]

df['tokens'] = df['Text'].apply(preprocess)
df['clean_text'] = df['tokens'].apply(' '.join)
ex = df.iloc[0]
print('Original :', ex.Text); print('Tokens   :', ex.tokens); print('Stemmed  :', [stem.stem(t) for t in ex.tokens])
"""),
('md', "### Sentiment scoring with TextBlob and NLTK's VADER"),
('code', """
from textblob import TextBlob
from nltk.sentiment import SentimentIntensityAnalyzer
sia = SentimentIntensityAnalyzer()

df['tb_polarity'] = df['Text'].apply(lambda t: TextBlob(t).sentiment.polarity)
df['vader'] = df['Text'].apply(lambda t: sia.polarity_scores(t)['compound'])
cls = lambda x, th=0.05: 'Positive' if x > th else 'Negative' if x < -th else 'Neutral'
df['TextBlob_pred'] = df['tb_polarity'].apply(cls)
df['VADER_pred']    = df['vader'].apply(cls)

for m in ['TextBlob_pred','VADER_pred']:
    print(f'{m:14s} accuracy vs mapped labels: {accuracy_score(df.Label, df[m]):.1%}')
print('Majority-class baseline:', f'{df.Label.value_counts(normalize=True).max():.1%}')
print('\\nVADER report'); print(classification_report(df.Label, df.VADER_pred, digits=3))
"""),
('code', """
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
order = ['Positive','Neutral','Negative']; pal = {'Positive':'#2ca02c','Neutral':'#7f7f7f','Negative':'#d62728'}
sns.countplot(data=df, x='Label', order=order, palette=pal, ax=ax[0]); ax[0].set_title('Labelled sentiment (mapped)')
sns.countplot(data=df, x='VADER_pred', order=order, palette=pal, ax=ax[1]); ax[1].set_title('Predicted by VADER'); ax[1].set_xlabel('Sentiment')
sns.countplot(data=df, x='TextBlob_pred', order=order, palette=pal, ax=ax[2]); ax[2].set_title('Predicted by TextBlob'); ax[2].set_xlabel('Sentiment')
save('nlp_sentiment_distribution.png')

cm = pd.crosstab(df.Label, df.VADER_pred).reindex(index=order, columns=order, fill_value=0)
plt.figure(figsize=(5.5,4.5)); sns.heatmap(cm, annot=True, fmt='d', cmap='Blues'); plt.xlabel('VADER prediction'); plt.ylabel('Mapped label'); plt.title('Labels vs VADER')
save('nlp_vader_confusion.png')

plt.figure(figsize=(8,4.5)); sns.boxplot(data=df, x='Label', y='vader', order=order, palette=pal)
plt.title('VADER compound score by labelled sentiment'); plt.ylabel('VADER compound score')
save('nlp_vader_by_label.png')

print('Platform × sentiment (row %):'); print((pd.crosstab(df.Platform, df.Label, normalize='index')*100).round(1))
"""),
('code', """
from wordcloud import WordCloud
from collections import Counter
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for ax, (lab, cmap) in zip(axes, [('Positive','Greens'),('Neutral','Greys'),('Negative','Reds')]):
    freq = Counter(t for toks in df.loc[df.Label==lab,'tokens'] for t in toks)
    wc = WordCloud(width=700, height=450, background_color='white', colormap=cmap, max_words=80, random_state=1).generate_from_frequencies(freq)
    ax.imshow(wc, interpolation='bilinear'); ax.axis('off'); ax.set_title(f'{lab} posts', fontsize=14)
save('nlp_wordclouds.png')
for lab in order:
    print(lab, '->', Counter(t for toks in df.loc[df.Label==lab,'tokens'] for t in toks).most_common(10))
"""),
('md', """### Findings — sentiment
* After mapping, the data is **59% positive, 27% negative, 14% neutral**, and this split is nearly identical across Twitter, Instagram and Facebook.
* **VADER agrees with the mapped labels 77% of the time** (baseline of always guessing "Positive": 59%). It is strong on positive and negative posts (F1 ≈ 0.84–0.85) but weak on neutral ones (F1 ≈ 0.30).
* **TextBlob only reaches about 48%**, below the majority baseline, because many posts are poetic or metaphorical ("echoes", "shattered", "labyrinth") and TextBlob's lexicon rates them as neutral. VADER is the better choice for this dataset.
* Word clouds are clearly different: positive posts are about *joy, friends, nature, laughter, beauty*; negative posts about *despair, shattered, lost, echo, heart*; neutral posts about *curiosity, nostalgia, journey, acceptance*.
* Caveat: the "true" labels come from our own emotion-to-polarity mapping, so agreement figures depend on that judgement call.
"""),
('md', "✅ **Level 3 (Tasks 1 and 3) complete.**"),
]
build('notebooks/Level3_Advanced.ipynb', cells)
