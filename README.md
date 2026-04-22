# 📱 App Review Sentiment Analyzer

> 5-algorithm NLP benchmark — individual model analysis — complaint keyword extraction — live sentiment prediction

**[🚀 Live Demo](https://mobile-sentiment-analyzer-z5v4haqfiek2nkw5thhoc6.streamlit.app/)** &nbsp;·&nbsp; [LinkedIn](https://www.linkedin.com/in/gayathri-kambidi-0714j/) &nbsp;·&nbsp; [GitHub](https://github.com/gkammidi-prog)

---

## The Problem

Mobile app teams receive thousands of user reviews daily — unstructured, noisy, and impossible to read manually. Identifying sentiment trends, flagging complaint spikes, and extracting the exact words driving 1-star reviews enables product teams to prioritise fixes, reduce churn, and respond to user pain before it becomes a crisis. This system does all three — automatically, explainably, and at scale.

---

## Results

| Model | Accuracy | F1 (macro) | Precision | Recall |
|-------|----------|------------|-----------|--------|
| Logistic Regression | **0.715** | **0.555** | **0.603** | **0.581** |
| Linear SVM | 0.675 | 0.555 | 0.561 | 0.563 |
| Random Forest | 0.706 | 0.522 | 0.617 | 0.563 |
| Naive Bayes | 0.716 | 0.518 | 0.476 | 0.567 |
| Gradient Boosting | 0.668 | 0.500 | 0.524 | 0.536 |

> **Key insight — the opposite of the e-commerce project:** On tabular session data, XGBoost dominated. On sparse TF-IDF text vectors, Logistic Regression won. Gradient Boosting ranked last. The data type determines the algorithm — never convention.

---

## What This System Does

- Classifies app reviews as **Positive / Neutral / Negative** using 5 NLP algorithms
- Benchmarks all models on the **same TF-IDF features and train/test split** — fair, documented, reproducible
- Shows **individual model deep-dive** — Confusion Matrix, per-class F1, top predictive words per sentiment
- Extracts the **top complaint keywords** from 1-star reviews — real product intelligence
- Deployed as a **live 5-tab Streamlit dashboard** with real-time prediction on any review text

---

## Live Dashboard

```
Tab 1 — Individual Model Analysis
  Select any of 5 models → Confusion Matrix · per-class F1 ·
  top predictive words per sentiment class

Tab 2 — Head-to-Head Comparison
  All 5 models in one table · 4 metric bar charts ·
  sentiment distribution in dataset

Tab 3 — Why Logistic Regression Won
  Documented reasoning — why linear models beat tree-based models
  on sparse TF-IDF vectors, why Gradient Boosting ranked last

Tab 4 — Complaint Keyword Extraction
  Top 20 words driving 1-star reviews · business insight per keyword ·
  sentiment breakdown across 12,000+ reviews

Tab 5 — Live Sentiment Predictor
  Type any app review → get sentiment + top words driving prediction
```

👉 **[Try it live](https://mobile-sentiment-analyzer-z5v4haqfiek2nkw5thhoc6.streamlit.app/)**

---

## Engineering Decisions

**5-model NLP benchmark — not just one algorithm**
Naive Bayes, Logistic Regression, Linear SVM, Random Forest, Gradient Boosting — all trained on identical TF-IDF features. Every metric documented. Winner selected by F1 (macro) — the right metric for imbalanced multi-class classification.

**TF-IDF over bag-of-words**
TF-IDF down-weights common words (the, is, a) and up-weights distinctive words (crash, premium, sync). Bigrams included (`ngram_range=(1,2)`) to capture phrases like "not working" and "too expensive" that unigrams miss.

**F1 macro over accuracy**
The dataset has class imbalance — Positive (46%), Negative (40%), Neutral (16%). Accuracy hides poor performance on the minority Neutral class. F1 macro treats every class equally — the only honest metric for multi-class imbalanced problems.

**Why linear models win on text — the core NLP insight**
TF-IDF produces high-dimensional sparse vectors (5,000+ features, mostly zeros). Tree-based models like Gradient Boosting split one feature at a time — in sparse space, most splits carry no signal. Linear models draw a hyperplane through the full feature space simultaneously, finding the optimal separation between "amazing love perfect" and "crash broken terrible" directly. This is why Gradient Boosting ranked last (F1 0.500) while Logistic Regression won (F1 0.555) — and the opposite pattern from the e-commerce project where XGBoost dominated.

**Complaint keyword extraction as product intelligence**
Top 1-star keywords: `premium, ads, sync, update, working, account, free, crash`. These are not just NLP outputs — they are a product roadmap. Paywalls, ad frequency, sync reliability, and update stability are the four highest-priority issues users care about.

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| NLP | TF-IDF Vectorizer · bigrams · stop word removal |
| Modeling | Logistic Regression · Linear SVM · Naive Bayes · Random Forest · Gradient Boosting |
| Data | Pandas · NumPy · scikit-learn |
| Visualization | Matplotlib · Seaborn |
| Deployment | Streamlit Cloud |

---

## Project Structure

```
mobile-sentiment-analyzer/
├── streamlit_app.py     # Live dashboard — 5 tabs, all 5 models, keyword extraction
├── model.py             # Standalone training pipeline
├── requirements.txt     # Pinned dependencies
└── README.md
```

---

## Run Locally

```bash
git clone https://github.com/gkammidi-prog/mobile-sentiment-analyzer
cd mobile-sentiment-analyzer
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Place `reviews.csv` from Kaggle into the `data/` folder for real data.
Without it, the app generates realistic synthetic review data automatically.

---

## Dataset

| Dataset | Size | Source |
|---------|------|--------|
| Google Play Store Reviews | 12,495 reviews · 12 features | Kaggle (prakharrathi25) |

Key columns used: `content` (review text) · `score` (1–5 star rating → sentiment label)

---

## Portfolio

| Project | Domain | Highlight |
|---------|--------|-----------|
| **Mobile Sentiment Analyzer** *(this repo)* | Mobile / NLP | 5-model NLP benchmark · Linear wins over XGBoost |
| E-Commerce Cart Abandonment | Retail | 6-model benchmark · XGBoost AUC 0.999 |
| Credit Risk & Fraud Detection | Banking | AUC 0.869 · Fraud Recall 75% |
| Medicare HCC Risk Score | Healthcare | Recall 90.5% · 71,518 encounters |

---

## Author

**Gayathri Kammidi**
MS Computer Science · Governors State University · May 2026
4+ years in Data Engineering & ML — GCP · BigQuery · Airflow · Python · NLP · XGBoost

[LinkedIn](https://www.linkedin.com/in/gayathri-kambidi-0714j/) · [GitHub](https://github.com/gkammidi-prog)
