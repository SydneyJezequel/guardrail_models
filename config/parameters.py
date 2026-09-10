# ------------- Paramètres du filtre Heuristique -------------
# Seuil à partir duquel la requête est considérée comme complexe :
SEUIL_DE_COMPLEXITE=4
SEUIL_DE_SIMPLICITE=0

# Termes utilisés pour définir la complexité d'une requête :
COMPLEX_QUERY_TERMS = r'\b(optimise|architecture|corrige|analyse|refactor|dépanne|scenario|évalue|génère|explique|propose|implémente|design|reflechi|compose|combine|stratégie|benchmark|audit)\b'
SIMPLE_QUERY_TERMS = r'\b(traduire|résume|date|capitale)\b'
CONNECTORS = r'\b(et|ou|mais|donc|car|ensuite|en même temps|tout en)\b'



# ------------- Paramètres du Classifieur -------------
# Modèle d'encodage :
EMBEDDED_MODEL = 'all-MiniLM-L6-v2'

# Classificateur :
CLF_PATH = 'classifier.joblib'                     # Installer  Fichier du modèle ML sauvegardé
SEUIL_DE_CONFIANCE_CLASSIFICATEUR = 0.8            # Seuil de confiance minimal pour accepter la prédiction du modèle



# ------------- Paramètres du LLM -------------
SLM_MODEL = "distilbert-finetuned-classification"
SLM_MODEL_TASK = "text-classification"

