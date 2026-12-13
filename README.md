# Syntecxhub – Amazon Customers Sentiment Analysis

Internship project (Data Analysis, Project 2) for **@Syntecxhub**.

Analysis of Amazon Fine Food Reviews to understand how customers feel about products,
how sentiment relates to star ratings, and what drives positive and negative feedback.

## Dataset
[Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)
(Stanford SNAP, CC0). About 568,000 reviews from 2000 to 2012.
A random sample of **30,000 reviews** is used so the analysis runs in about 30 seconds
(change `SAMPLE_SIZE` in the script to use more).

## Project objectives and how they are covered
| Objective | What was done |
|---|---|
| Analyze Amazon product reviews dataset | Loaded, removed nulls and duplicate reviews, sampled 30k rows |
| Clean and preprocess review text | Lowercased, removed HTML/links/symbols, removed stopwords (kept negations like "not") |
| Sentiment classification | VADER lexicon: Positive (>= 0.05), Negative (<= -0.05), Neutral otherwise |
| Patterns in feedback and ratings | Sentiment vs star rating crosstab, heatmap, mismatch analysis |
| Visualize distribution and trends | 10 charts (see `outputs/`) |
| Insights for improvement | `outputs/insights_summary.txt` and the section below |

Bonus: a TF-IDF + Logistic Regression model trained on star-rating labels.

## How to run
```bash
pip install -r requirements.txt
# put Reviews.csv inside the data/ folder
python amazon_sentiment_analysis.py
```
Results are saved in the `outputs/` folder.

## Project structure
```
Syntecxhub_Amazon_Sentiment_Analysis/
├── amazon_sentiment_analysis.py   # full analysis script
├── requirements.txt
├── README.md
├── data/                          # put Reviews.csv here
└── outputs/                       # charts, CSVs, insights
```

## Key results (30,000 reviews)
- **Sentiment split:** 87.5% positive, 10.3% negative, 2.3% neutral.
- **Ratings are very positive:** 64% of reviews are 5 stars, only 9% are 1 star.
- **Sentiment follows ratings:** 94.9% of 5-star reviews have positive text, compared with 49.5% of 1-star reviews.
- **Mismatches:** 2,382 low-rated reviews (1-2 stars) have positive text, and 968 high-rated reviews (4-5 stars) have negative text, often caused by sarcasm or mixed opinions.
- **VADER vs star ratings:** they agree about 79.7% of the time.
- **Trend:** average sentiment is stable at about 0.64 to 0.70 from 2007 to 2012 (earlier years have too few reviews to judge).
- **ML model:** Logistic Regression reaches 78.5% accuracy. It is strong on Positive (F1 0.89), fair on Negative (0.64) and weak on Neutral (0.30), because neutral reviews are rare and subtle.

### What customers complain about
Words most specific to negative reviews include *disappointed, bad, problem, money, bitter, away, company*.
The model's strongest negative signals are *awful, worst, terrible, horrible, waste, threw, disgusting*.
This points to disappointing taste or quality, wasted money, and products that were thrown away.

### What customers love
Words most specific to positive reviews include *perfect, amazing, awesome, fantastic, favorite, easy, subscribe*.

### Recommendations
1. Investigate the lowest-sentiment products (`outputs/product_sentiment_summary.csv`) and fix the issues customers name (taste, quality, value for money).
2. Pay attention to review text, not only stars: some low-star reviews are positive in tone and some 5-star reviews contain complaints.
3. Highlight what customers praise (taste, ease of use, gift or friend recommendations, subscribe-and-save) in product listings.
4. Monitor sentiment over time to catch quality drops early.

## Limitations
- VADER is rule-based and can miss sarcasm. It rarely returns "Neutral" on long reviews.
- Only a 30k sample is used, and the data ends in 2012.
- Product-level results use products with at least 5 reviews in the sample.

## Tools
Python, pandas, NLTK (VADER), scikit-learn, matplotlib, seaborn, WordCloud.
