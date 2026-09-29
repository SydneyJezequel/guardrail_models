"""
Régression logistique pour la classer les requêtes -> SLM / LLM.
"""

import os
import sys
import csv
import json
from collections import Counter
import numpy as np
import joblib
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from config.parameters import EMBEDDINGS_MODEL as EMB_MODEL_NAME





# --- Config - Chargement des emplacements ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, 'data', 'dataset_augmented_full.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, 'classifier.joblib')
METADATA_PATH = os.path.join(MODEL_DIR, 'metadata.json')





# --- Chargement des données ---
texts, labels = [], []
with open(DATASET_PATH, encoding='utf-8') as f:
    for row in csv.DictReader(f):
        texts.append(row['text'])
        labels.append(row['label'])
# Logs :
n_total = len(texts)
counts = Counter(labels)
print(f"Taille totale du dataset : {n_total} exemples")
for label, count in counts.most_common():
    print(f"  - {label} : {count} exemples ({count / n_total * 100:.1f}%)")
print()





# --- Vectorisation (embeddings) du dataset  ---
print(f"Calcul des embeddings avec '{EMB_MODEL_NAME}'...")
emb_model = SentenceTransformer(EMB_MODEL_NAME)
X_emb = emb_model.encode(texts)
y = np.array(labels)





# --- Grid search ---
# Grid search sur C (régularisation -> Compromis ajustement entrainement et simplicité modèle).
# CV (cross-validation) pour l'évaluation sur l'intégralité des données.
param_grid = {'C': np.round(np.arange(0.3, 3.01, 0.1), 2)}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    LogisticRegression(max_iter=1000),
    param_grid=param_grid,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
)
grid.fit(X_emb, y)

best_C = grid.best_params_['C']
print(f"Meilleur C (sur tout le dataset) : {best_C}")
print(f"Score CV : {grid.best_score_:.3f}\n")





# --- Entraînement sur 100% des données avec le meilleur C ---
final_model = LogisticRegression(max_iter=1000, C=best_C)
final_model.fit(X_emb, y)





# --- Sauvegarde du modèle ---
joblib.dump(final_model, MODEL_PATH)
print(f"Modèle sauvegardé : {MODEL_PATH}")





# --- Sauvegarde des métadonnées (pour predict.py) ---
metadata = {
    'embedding_model': EMB_MODEL_NAME,
    'classes': sorted(counts.keys()),
    'best_C': best_C,
    'cv_score': grid.best_score_,
    'n_train_examples': n_total,
}
with open(METADATA_PATH, 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)
print(f"Métadonnées sauvegardées : {METADATA_PATH}")

