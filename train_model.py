# train_model.py
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import numpy as np

model = SentenceTransformer('all-mpnet-base-v2')

def featurize(texts, batch_size=32):
    return model.encode(texts, show_progress_bar=True)

if __name__ == '__main__':
    df = pd.read_csv('synthetic_resumes.csv')
    # Combine job_desc and resume_text as a single input
    combined = (df['job_desc'] + ' [SEP] ' + df['resume_text']).tolist()
    X = featurize(combined)
    y = df['label'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:,1]
    print(classification_report(y_test, preds))
    try:
        print('AUC:', roc_auc_score(y_test, probs))
    except:
        pass
    joblib.dump(clf, 'resume_clf.joblib')
    print('Saved resume_clf.joblib')
