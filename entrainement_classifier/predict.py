import os
import json
import sys

import joblib
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'classifier.joblib')
METADATA_PATH = os.path.join(MODEL_DIR, 'metadata.json')

# --- Chargement du modèle et des métadonnées ---
model = joblib.load(MODEL_PATH)
with open(METADATA_PATH, encoding='utf-8') as f:
    metadata = json.load(f)

emb_model = SentenceTransformer(metadata['embedding_model'])


def predict(text: str):
    """Prédit la classe (SLM / LLM) d'un texte, avec les probabilités associées."""
    embedding = emb_model.encode([text])
    predicted_label = model.predict(embedding)[0]
    probabilities = model.predict_proba(embedding)[0]

    proba_dict = dict(zip(model.classes_, probabilities))
    return predicted_label, proba_dict


if __name__ == '__main__':
    # Texte passé en argument de ligne de commande, sinon exemple par défaut
    if len(sys.argv) > 1:
        input_text = ' '.join(sys.argv[1:])
    else:
        input_text = "Explique-moi la théorie de la relativité en détail avec des exemples complexes."

    label, probas = predict(input_text)

    print(f"Texte : {input_text}")
    print(f"Classe prédite : {label}")
    print("Probabilités :")
    for cls, p in sorted(probas.items(), key=lambda x: -x[1]):
        print(f"  - {cls} : {p:.3f}")
