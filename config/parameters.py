
# ------------- Paramètres du filtre Heuristique -------------
# Seuils à partir duquel la requête est considérée comme complexe ou simple :
SEUIL_DE_COMPLEXITE=4
SEUIL_DE_SIMPLICITE=-1

# Termes utilisés pour définir la complexité d'une requête :
COMPLEX_QUERY_TERMS = r'\b(optimise|architecture|corrige|analyse|refactor|dépanne|scenario|évalue|génère|explique|propose|implémente|design|reflechi|compose|combine|stratégie|benchmark|audit)\b'
SIMPLE_QUERY_TERMS = r'\b(date|capitale)\b'
CONNECTORS = r'\b(et|ou|mais|donc|car|ensuite|en même temps|tout en)\b'



# ------------- Paramètres du Classifieur -------------
# Modèle d'encodage :
EMBEDDINGS_MODEL = 'paraphrase-multilingual-MiniLM-L12-v2'

# Classificateur :
CLF_PATH = 'entrainement_classifier/models/classifier.joblib'  #  Fichier du modèle ML sauvegardé
SEUIL_DE_CONFIANCE_CLASSIFICATEUR = 0.8                        # Seuil de confiance pour accepter la prédiction du modèle



# ------------- Paramètres du SLM -------------
SLM_MODEL = "entrainement_classifier/models/slm_camembert"
SLM_MODEL_TASK = "text-classification"

