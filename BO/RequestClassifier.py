import joblib
from sentence_transformers import SentenceTransformer
from config.parameters import EMBEDDINGS_MODEL, CLF_PATH, SEUIL_DE_CONFIANCE_CLASSIFICATEUR
from config.paths import resolve






class RequestClassifier:
    """ Classificateur ML """



    def __init__(self, embeddings_model_name=EMBEDDINGS_MODEL, clf_path=CLF_PATH, confidence_threshold
            =SEUIL_DE_CONFIANCE_CLASSIFICATEUR):
                """ Constructeur """
                self.embeddings_model = SentenceTransformer(embeddings_model_name)
                self.classifier = joblib.load(resolve(clf_path))
                self.confidence_threshold = confidence_threshold



    def apply_classifier(self, request):
            """ Application du Classifieur """
            # Conversion en vecteur :
            embeddings = self.embeddings_model.encode([request])
            # Classement de la requête :
            proba = self.classifier.predict_proba(embeddings)[0]
            # Routage de la requête :
            if max(proba) > self.confidence_threshold:
                return self.classifier.classes_[proba.argmax()]
            return None

