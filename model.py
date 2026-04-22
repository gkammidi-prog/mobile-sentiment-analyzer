import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, f1_score,
                             precision_score, recall_score)
import joblib
import warnings
warnings.filterwarnings('ignore')

# ── Step 1: Load data ──────────────────────────────────
print("Loading data...")
df = pd.read_csv('data/reviews.csv')
print(f"Loaded {len(df)} reviews")

# ── Step 2: Label sentiment from score ────────────────
print("\nCreating sentiment labels...")
def label_sentiment(score):
    if score >= 4:
        return 'Positive'
    elif score == 3:
        return 'Neutral'
    else:
        return 'Negative'

df['sentiment'] = df['score'].apply(label_sentiment)
print(df['sentiment'].value_counts())

# ── Step 3: Clean text ────────────────────────────────
print("\nCleaning text...")
df = df.dropna(subset=['content'])
df['content'] = df['content'].astype(str)
df = df[df['content'].str.len() > 5]
print(f"After cleaning: {len(df)} reviews")

# ── Step 4: Features and labels ───────────────────────
X = df['content']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining: {len(X_train)} | Testing: {len(X_test)}")

# ── Step 5: TF-IDF vectorization ──────────────────────
print("\nVectorizing text with TF-IDF...")
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2),
                              stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)
print(f"Feature matrix: {X_train_vec.shape}")

# ── Step 6: Train all 5 models ────────────────────────
models = {
    'Naive Bayes':        MultinomialNB(),
    'Logistic Regression':LogisticRegression(max_iter=1000, random_state=42),
    'Linear SVM':         LinearSVC(random_state=42, max_iter=2000),
    'Random Forest':      RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting':  GradientBoostingClassifier(n_estimators=100, random_state=42)
}

results = []
trained_models = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_vec, y_train)
    preds = model.predict(X_test_vec)
    acc  = accuracy_score(y_test, preds)
    f1   = f1_score(y_test, preds, average='macro')
    prec = precision_score(y_test, preds, average='macro')
    rec  = recall_score(y_test, preds, average='macro')
    trained_models[name] = model
    results.append({
        'Model':     name,
        'Accuracy':  round(acc, 3),
        'F1 (macro)':round(f1, 3),
        'Precision': round(prec, 3),
        'Recall':    round(rec, 3)
    })
    print(f"  Accuracy: {acc:.3f} | F1: {f1:.3f}")

# ── Step 7: Comparison table ──────────────────────────
results_df = pd.DataFrame(results).sort_values('F1 (macro)', ascending=False)
print("\n── Final Comparison ──")
print(results_df.to_string(index=False))

# ── Step 8: Save best model ───────────────────────────
best_name = results_df.iloc[0]['Model']
best_model = trained_models[best_name]
joblib.dump(best_model, 'best_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
results_df.to_csv('model_results.csv', index=False)

# ── Step 9: Top complaint keywords ───────────────────
print("\n── Top complaint keywords from 1-star reviews ──")
negative_reviews = df[df['sentiment'] == 'Negative']['content']
neg_vec = vectorizer.transform(negative_reviews)
feature_names = vectorizer.get_feature_names_out()
scores = np.asarray(neg_vec.mean(axis=0)).flatten()
top_idx = scores.argsort()[-20:][::-1]
print([feature_names[i] for i in top_idx])

print(f"\nBest model: {best_name} — saved!")