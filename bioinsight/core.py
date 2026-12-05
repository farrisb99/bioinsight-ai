"""Synthetic-only validation demonstration; no clinical claims."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COHORTS = [
    {'accession': 'GSE99039', 'role': 'Candidate discovery cohort', 'description': 'Whole blood; idiopathic Parkinson’s disease, controls and other groups', 'source': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE99039'},
    {'accession': 'GSE6613', 'role': 'Candidate external cohort', 'description': 'Whole blood; Parkinson’s disease, healthy and neurological disease controls', 'source': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE6613'},
    {'accession': 'GSE72267', 'role': 'Candidate external cohort', 'description': 'Blood transcriptomics of drug-naïve sporadic Parkinson’s disease', 'source': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72267'},
]
FEATURES = [f'synthetic_feature_{i:02d}' for i in range(1, 13)]

def simulate_cohort(n, seed, external=False):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    x = rng.normal(size=(n, len(FEATURES)))
    x[:, :4] += y[:, None] * (0.45 if external else 1.15)
    if external:
        x[:, :4] += 0.8  # deliberately simulate a measurement shift
    df = pd.DataFrame(x, columns=FEATURES)
    df['label'] = y
    df['sample_id'] = [f'{"EXT" if external else "DEV"}-{i:04d}' for i in range(n)]
    return df

def evaluate_demo(seed=42):
    discovery = simulate_cohort(360, seed)
    external = simulate_cohort(180, seed + 1, external=True)
    train, holdout = train_test_split(discovery, test_size=0.3, random_state=seed, stratify=discovery['label'])
    models = {'Dummy baseline': DummyClassifier(strategy='prior'), 'Logistic regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))}
    rows, curves = [], {}
    for name, model in models.items():
        model.fit(train[FEATURES], train['label'])
        for cohort, frame in [('Internal holdout', holdout), ('External synthetic cohort', external)]:
            y = frame['label']
            p = model.predict_proba(frame[FEATURES])[:, 1]
            tn, fp, fn, tp = confusion_matrix(y, p >= 0.5, labels=[0, 1]).ravel()
            rows.append({'Model': name, 'Cohort': cohort, 'N': len(frame), 'ROC-AUC': roc_auc_score(y,p), 'Average precision': average_precision_score(y,p), 'Sensitivity': tp/(tp+fn), 'Specificity': tn/(tn+fp)})
            fpr,tpr,_ = roc_curve(y,p)
            curves[(name,cohort)] = pd.DataFrame({'False positive rate':fpr,'True positive rate':tpr})
    return pd.DataFrame(rows), curves
