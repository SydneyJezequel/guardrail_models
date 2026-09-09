import joblib
from sentence_transformers import SentenceTransformer
from config.parameters import EMBEDDED_MODEL, CLF_PATH, SEUIL_DE_CONFIANCE_CLASSIFICATEUR





class RequestClassifier:
    """ Classificateur ML """



    def __init__(self, emb_model_name=EMBEDDED_MODEL, clf_path=CLF_PATH, confidence_threshold
=SEUIL_DE_CONFIANCE_CLASSIFICATEUR):
        """ Constructeur """
        self.emb_model = SentenceTransformer(emb_model_name)
        self.clf = joblib.load(clf_path)
        self.confidence_threshold = confidence_threshold



    def apply_classifier(self, request):
        """ Application du Classifieur """

        # Conversion en vecteur :
        emb = self.emb_model.encode([request])

        # Classement de la requête :
        proba = self.clf.predict_proba(emb)[0]

        # routage de la requête :
        if max(proba) > self.confidence_threshold:
            return self.clf.classes_[proba.argmax()]
        return None

