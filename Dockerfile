# --- Image légère Python 3.11 : requis par scikit-learn==1.9.1 (utilisé pour entraîner classifier.joblib) ---
FROM python:3.11-slim


# --- Variables d'environnement ---
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
ENV HF_HOME=/app/.cache/huggingface


# --- Répertoire de travail ---
WORKDIR /app


# --- Dépendances système pour la compilation des packages Python ---
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*


# --- 1. Dépendances Python ---
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu


# --- 2. Pré-téléchargement du modèle d'embedding Hugging Face ---
COPY config/ /app/config/
RUN python -c "from config.parameters import EMBEDDINGS_MODEL; from sentence_transformers import SentenceTransformer; SentenceTransformer(EMBEDDINGS_MODEL)"

# --- 3. Reste du projet (inclut entrainement_classifier/models/ (classifier.joblib + slm_camembert/) ---
COPY . /app/


# --- 4. Utilisateur non-privilégié (bonne pratique : éviter de tourner en root) ---
RUN useradd -m appuser && chown -R appuser:appuser /app
USER appuser


# --- 5. Lancement du serveur Flask (IHM navigateur) sur le port 5000 ---
EXPOSE 5000
CMD ["python", "main.py"]

