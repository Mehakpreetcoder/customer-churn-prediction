"""Trains the churn model and saves everything the Streamlit app needs into ./models.
Run:  python train_model.py   (customer_churn_nlp.csv must be in the same folder)"""
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

NUM = ["Tenure", "MonthlyCharges", "SupportTickets"]


def train(csv="customer_churn_nlp.csv", out="models"):
    df = pd.read_csv(csv)
    # Split FIRST so the TF-IDF vocabulary never sees test data (no leakage)
    tr, te = train_test_split(df, test_size=0.2, random_state=42, stratify=df["Churn"])

    tfidf = TfidfVectorizer(max_features=100, stop_words="english", ngram_range=(1, 2))
    tfidf.fit(tr["CustomerFeedback"])
    text_names = ["tfidf_" + w for w in tfidf.get_feature_names_out()]

    def build(d):
        x = d[NUM].astype(float).reset_index(drop=True)
        for c in ("One year", "Two year"):
            x["Contract_" + c] = (d["Contract"].values == c).astype(int)
        t = pd.DataFrame(tfidf.transform(d["CustomerFeedback"]).toarray(), columns=text_names)
        return pd.concat([x, t], axis=1)

    Xtr, Xte = build(tr), build(te)
    model = RandomForestClassifier(n_estimators=200, random_state=42).fit(Xtr, tr["Churn"])
    pred, prob = model.predict(Xte), model.predict_proba(Xte)[:, 1]

    imp = pd.Series(model.feature_importances_, index=Xtr.columns).sort_values(ascending=False)
    meta = {
        "metrics": {"Accuracy": accuracy_score(te["Churn"], pred),
                    "Precision": precision_score(te["Churn"], pred),
                    "Recall": recall_score(te["Churn"], pred),
                    "F1-score": f1_score(te["Churn"], pred),
                    "ROC-AUC": roc_auc_score(te["Churn"], prob)},
        "confusion": confusion_matrix(te["Churn"], pred).tolist(),
        "importance": imp.head(12).to_dict(),
        "medians": df[NUM].median().to_dict(),
        "n_train": len(tr), "n_test": len(te),
    }
    os.makedirs(out, exist_ok=True)
    joblib.dump(model, f"{out}/customer_churn_model.pkl")
    joblib.dump(tfidf, f"{out}/tfidf_vectorizer.pkl")
    joblib.dump(list(Xtr.columns), f"{out}/feature_names.pkl")
    joblib.dump(text_names, f"{out}/text_feature_names.pkl")
    joblib.dump(meta, f"{out}/metadata.pkl")
    return meta


if __name__ == "__main__":
    m = train()
    print("Model trained and saved to ./models")
    for k, v in m["metrics"].items():
        print(f"  {k}: {v:.3f}")
