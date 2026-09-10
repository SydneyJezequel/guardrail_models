FROM python:3.10-slim


# Créé le répertoire :
WORKDIR /app

# Installe les paquets systèmes :
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc git && \
    rm -rf /var/lib/apt/lists/*

# Copie le fichier de dépendances :
COPY requirements.txt .

# Installe les dépendances :
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copie le projet :
COPY . .

# Démarre le conteneur :
CMD ["python", "query_router.py"]