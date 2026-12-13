"""
Syntecxhub Internship - Project 2
Amazon Customers Sentiment Analysis
Dataset: Amazon Fine Food Reviews (Kaggle / Stanford SNAP)

HOW TO RUN (VS Code):
1. Put Reviews.csv in the data/ folder (or next to this file).
2. Install libraries (once), in the VS Code terminal:
   pip install pandas numpy matplotlib seaborn nltk wordcloud scikit-learn
3. Run:  python amazon_sentiment_analysis.py
   (or click the "Run Python File" play button at the top right)

All charts are saved in the "outputs" folder, so nothing blocks the run.
"""

import math
import os
import re
from collections import Counter

import matplotlib
import matplotlib.pyplot as plt
import nltk
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)
from sklearn.model_selection import train_test_split
from wordcloud import WordCloud

# ----------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------
CSV_FILE = "Reviews.csv"
SAMPLE_SIZE = 30000          # use None to analyse all ~568k reviews (slow)
SHOW_PLOTS = False           # True = also pop up each chart window
OUT_DIR = "outputs"
RANDOM_STATE = 42

os.makedirs(OUT_DIR, exist_ok=True)
if not SHOW_PLOTS:
    matplotlib.use("Agg")    # draw charts without opening windows
sns.set_theme(style="whitegrid")


def save_plot(name):
    """Save the current figure into the outputs folder."""
    path = os.path.join(OUT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    if SHOW_PLOTS:
        plt.show()
    plt.close()
    print(f"   saved -> {path}")


# ----------------------------------------------------------------------
# STEP 1: LOAD DATA
# ----------------------------------------------------------------------
print("\n[1/8] Loading data...")
# look for the dataset in the project folder or in the data/ folder
for candidate in (CSV_FILE, os.path.join("data", CSV_FILE)):
    if os.path.exists(candidate):
        CSV_FILE = candidate
        break
else:
    raise FileNotFoundError(
        "Reviews.csv not found. Put it in the data/ folder "
        "(or next to this script)."
    )

df = pd.read_csv(CSV_FILE)
print(f"   original rows: {len(df):,}")

cols = ["ProductId", "Score", "Summary", "Text", "Time"]
df = df[cols].dropna(subset=["Text", "Score"]).drop_duplicates(subset=["Text"])

if SAMPLE_SIZE and len(df) > SAMPLE_SIZE:
    df = df.sample(SAMPLE_SIZE, random_state=RANDOM_STATE)

df = df.reset_index(drop=True)
df["Date"] = pd.to_datetime(df["Time"], unit="s")
df["Year"] = df["Date"].dt.year
print(f"   rows used: {len(df):,}")

# ----------------------------------------------------------------------
# STEP 2: CLEAN TEXT
# ----------------------------------------------------------------------
print("\n[2/8] Cleaning text...")
nltk.download("stopwords", quiet=True)
nltk.download("vader_lexicon", quiet=True)

# keep negation words, they matter for sentiment
STOP = set(stopwords.words("english")) - {"not", "no", "nor", "never"}
# extra filler words that add no meaning for this dataset
STOP |= {"br", "one", "would", "get", "also", "really", "much", "even", "us"}


def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)          # remove HTML tags
    text = re.sub(r"http\S+", " ", text)        # remove links
    text = re.sub(r"[^a-z\s]", " ", text)       # keep letters only
    words = [w for w in text.split() if w not in STOP and len(w) > 2]
    return " ".join(words)


df["Clean"] = df["Text"].apply(clean_text)
print("   example:")
print("   before:", df["Text"].iloc[0][:100])
print("   after :", df["Clean"].iloc[0][:100])

# ----------------------------------------------------------------------
# STEP 3: SENTIMENT CLASSIFICATION (VADER)
# ----------------------------------------------------------------------
print("\n[3/8] Classifying sentiment with VADER...")
sia = SentimentIntensityAnalyzer()

# VADER works best on the ORIGINAL text (uses punctuation and capitals)
df["Compound"] = df["Text"].apply(lambda t: sia.polarity_scores(t)["compound"])


def label_from_compound(score):
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


df["Sentiment"] = df["Compound"].apply(label_from_compound)

# Star-rating based label (used as "ground truth" for comparison / ML)
df["Rating_Label"] = df["Score"].apply(
    lambda s: "Positive" if s >= 4 else ("Neutral" if s == 3 else "Negative")
)

dist = df["Sentiment"].value_counts()
dist_pct = (df["Sentiment"].value_counts(normalize=True) * 100).round(2)
print("\n   Sentiment distribution:")
for label in ["Positive", "Neutral", "Negative"]:
    print(f"   {label:9s}: {dist.get(label, 0):>7,}  ({dist_pct.get(label, 0)}%)")

vader_acc = accuracy_score(df["Rating_Label"], df["Sentiment"])
print(f"\n   VADER agreement with star ratings: {vader_acc:.1%}")

# ----------------------------------------------------------------------
# STEP 4: PATTERNS BETWEEN SENTIMENT AND RATINGS
# ----------------------------------------------------------------------
print("\n[4/8] Comparing sentiment with star ratings...")
ct = pd.crosstab(df["Score"], df["Sentiment"], normalize="index") * 100
print(ct.round(1))

mismatch_pos = df[(df["Score"] <= 2) & (df["Sentiment"] == "Positive")]
mismatch_neg = df[(df["Score"] >= 4) & (df["Sentiment"] == "Negative")]
print(f"\n   Low rating (1-2) but positive text : {len(mismatch_pos):,}")
print(f"   High rating (4-5) but negative text: {len(mismatch_neg):,}")

# ----------------------------------------------------------------------
# STEP 5: VISUALIZATIONS
# ----------------------------------------------------------------------
print("\n[5/8] Creating charts...")
order = ["Positive", "Neutral", "Negative"]
colors = {"Positive": "#2ca02c", "Neutral": "#ff9f1c", "Negative": "#d62728"}

# 5.1 Sentiment distribution
plt.figure(figsize=(7, 5))
ax = sns.countplot(x="Sentiment", data=df, order=order, hue="Sentiment",
                   palette=colors, legend=False)
for p in ax.patches:
    ax.annotate(f"{int(p.get_height()):,}",
                (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
plt.title("Sentiment Distribution of Amazon Reviews")
save_plot("01_sentiment_distribution.png")

# 5.2 Rating distribution
plt.figure(figsize=(7, 5))
sns.countplot(x="Score", data=df, hue="Score", palette="viridis", legend=False)
plt.title("Star Rating Distribution")
save_plot("02_rating_distribution.png")

# 5.3 Sentiment by star rating (heatmap)
plt.figure(figsize=(7, 5))
sns.heatmap(ct[order], annot=True, fmt=".1f", cmap="YlGnBu")
plt.title("Sentiment % within Each Star Rating")
save_plot("03_sentiment_vs_rating_heatmap.png")

# 5.4 Average compound score by rating
plt.figure(figsize=(7, 5))
sns.barplot(x="Score", y="Compound", data=df, hue="Score",
            palette="coolwarm", legend=False, errorbar=None)
plt.title("Average Sentiment Score by Star Rating")
save_plot("04_avg_sentiment_by_rating.png")

# 5.5 Sentiment trend over time (monthly, smoothed)
try:
    grp = df.set_index("Date")["Compound"].resample("ME")
except ValueError:   # older pandas
    grp = df.set_index("Date")["Compound"].resample("M")
monthly = grp.mean()
# ignore months with very few reviews (too noisy to trust)
monthly = monthly[grp.count() >= 20].dropna()
plt.figure(figsize=(11, 5))
plt.plot(monthly.index, monthly.values, alpha=0.4, label="Monthly average")
plt.plot(monthly.index, monthly.rolling(6, min_periods=1).mean(),
         linewidth=2.5, label="6-month rolling average")
plt.axhline(0, color="gray", linestyle="--", linewidth=1)
plt.title("Average Sentiment Over Time")
plt.ylabel("Average compound score")
plt.legend()
save_plot("05_sentiment_trend_over_time.png")

# 5.6 Sentiment mix by year (stacked %)
yearly = pd.crosstab(df["Year"], df["Sentiment"], normalize="index") * 100
yearly = yearly[[c for c in order if c in yearly.columns]]
yearly.plot(kind="bar", stacked=True, figsize=(10, 5),
            color=[colors[c] for c in yearly.columns])
plt.title("Sentiment Share by Year (%)")
plt.ylabel("Percent of reviews")
plt.legend(title="Sentiment", bbox_to_anchor=(1.02, 1), loc="upper left")
save_plot("06_sentiment_by_year.png")

# 5.7 Word clouds (positive vs negative)
for label, cmap, fname in [("Positive", "Greens", "07_wordcloud_positive.png"),
                           ("Negative", "Reds", "08_wordcloud_negative.png")]:
    text = " ".join(df[df["Sentiment"] == label]["Clean"])
    if text.strip():
        wc = WordCloud(width=1000, height=500, background_color="white",
                       colormap=cmap, max_words=120).generate(text)
        plt.figure(figsize=(10, 5))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title(f"Most Common Words in {label} Reviews")
        save_plot(fname)

# 5.8 Top words bar chart (positive vs negative)


def top_words(label, n=15):
    words = " ".join(df[df["Sentiment"] == label]["Clean"]).split()
    return Counter(words).most_common(n)


top_pos, top_neg = top_words("Positive"), top_words("Negative")


def distinctive_words(label, n=15, min_count=150):
    """Words much more common in this sentiment than in the others
    (log-ratio), so generic words like 'not' or 'good' drop out."""
    this = Counter(" ".join(df[df["Sentiment"] == label]["Clean"]).split())
    other = Counter(" ".join(df[df["Sentiment"] != label]["Clean"]).split())
    t_tot, o_tot = sum(this.values()), sum(other.values())
    scored = {
        w: math.log((c + 1) / t_tot) - math.log((other.get(w, 0) + 1) / o_tot)
        for w, c in this.items() if c >= min_count
    }
    return sorted(scored, key=scored.get, reverse=True)[:n]


dist_pos, dist_neg = distinctive_words("Positive"), distinctive_words("Negative")

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
for ax, data, title, color in [(axes[0], top_pos, "Top Words: Positive", "#2ca02c"),
                               (axes[1], top_neg, "Top Words: Negative", "#d62728")]:
    w, c = zip(*data)
    ax.barh(w[::-1], c[::-1], color=color)
    ax.set_title(title)
save_plot("09_top_words.png")

print("\n   Most MEANINGFUL words in NEGATIVE reviews:", dist_neg[:12])
print("   Most MEANINGFUL words in POSITIVE reviews:", dist_pos[:12])
print("\n   Top 10 words in NEGATIVE reviews:")
print("  ", [w for w, _ in top_neg[:10]])
print("   Top 10 words in POSITIVE reviews:")
print("  ", [w for w, _ in top_pos[:10]])

# ----------------------------------------------------------------------
# STEP 6: PRODUCT-LEVEL INSIGHTS
# ----------------------------------------------------------------------
print("\n[6/8] Finding best and worst products...")
prod = (df.groupby("ProductId")
          .agg(reviews=("Text", "count"),
               avg_sentiment=("Compound", "mean"),
               avg_rating=("Score", "mean"))
          .query("reviews >= 5")
          .sort_values("avg_sentiment"))

worst = prod.head(10)
best = prod.tail(10).iloc[::-1]
print("\n   10 products with LOWEST average sentiment (5+ reviews):")
print(worst.round(2))
print("\n   10 products with HIGHEST average sentiment (5+ reviews):")
print(best.round(2))

# ----------------------------------------------------------------------
# STEP 7: MACHINE LEARNING MODEL (bonus)
# ----------------------------------------------------------------------
print("\n[7/8] Training Logistic Regression model...")
# Train on star-rating labels so the model learns from real customer ratings
tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=3)
X = tfidf.fit_transform(df["Clean"])
y = df["Rating_Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train, y_train)
pred = model.predict(X_test)

print(f"\n   Model accuracy: {accuracy_score(y_test, pred):.1%}\n")
print(classification_report(y_test, pred))

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=order,
                                        cmap="Blues", ax=ax)
ax.set_title("Confusion Matrix - Logistic Regression")
save_plot("10_confusion_matrix.png")

# Most influential words according to the model
feature_names = tfidf.get_feature_names_out()
classes = list(model.classes_)
neg_idx, pos_idx = classes.index("Negative"), classes.index("Positive")
neg_words = [feature_names[i] for i in model.coef_[neg_idx].argsort()[-15:][::-1]]
pos_words = [feature_names[i] for i in model.coef_[pos_idx].argsort()[-15:][::-1]]
print("   Words that push a review toward NEGATIVE:", neg_words)
print("   Words that push a review toward POSITIVE:", pos_words)

# ----------------------------------------------------------------------
# STEP 8: SAVE RESULTS AND INSIGHTS
# ----------------------------------------------------------------------
print("\n[8/8] Saving results...")
df[["ProductId", "Score", "Date", "Text", "Compound", "Sentiment"]].to_csv(
    os.path.join(OUT_DIR, "reviews_with_sentiment.csv"), index=False)
prod.to_csv(os.path.join(OUT_DIR, "product_sentiment_summary.csv"))

summary = f"""
AMAZON CUSTOMER SENTIMENT ANALYSIS - KEY INSIGHTS
=================================================
Reviews analysed : {len(df):,}
Date range       : {df['Date'].min().date()} to {df['Date'].max().date()}

1. SENTIMENT SPLIT
   Positive: {dist_pct.get('Positive', 0)}%
   Neutral : {dist_pct.get('Neutral', 0)}%
   Negative: {dist_pct.get('Negative', 0)}%

2. RATINGS vs SENTIMENT
   VADER agrees with star-based labels {vader_acc:.1%} of the time.
   {len(mismatch_pos):,} low-rated reviews (1-2 stars) have positive text.
   {len(mismatch_neg):,} high-rated reviews (4-5 stars) have negative text.
   These mismatches often come from sarcasm or mixed reviews.

3. WHAT CUSTOMERS COMPLAIN ABOUT
   Words most specific to negative reviews:
   {', '.join(dist_neg[:12])}
   Most frequent words overall in negative reviews:
   {', '.join(w for w, _ in top_neg[:10])}

4. WHAT CUSTOMERS LOVE
   Words most specific to positive reviews:
   {', '.join(dist_pos[:12])}
   Most frequent words overall in positive reviews:
   {', '.join(w for w, _ in top_pos[:10])}

5. ML MODEL
   Logistic Regression accuracy: {accuracy_score(y_test, pred):.1%}
   Words linked to negative reviews: {', '.join(neg_words[:10])}

6. RECOMMENDATIONS
   - Investigate products with the lowest average sentiment (see
     product_sentiment_summary.csv) and fix the issues customers name.
   - Act on the recurring negative themes above (e.g. bad taste, wasted
     money, product thrown away, disappointment with quality).
   - Promote strengths customers praise (the top positive words) in listings.
   - Monitor the sentiment trend over time to catch quality drops early.
"""
with open(os.path.join(OUT_DIR, "insights_summary.txt"), "w", encoding="utf-8") as f:
    f.write(summary)

print(summary)
print(f"Done! Check the '{OUT_DIR}' folder for charts, CSVs and the insights summary.")
