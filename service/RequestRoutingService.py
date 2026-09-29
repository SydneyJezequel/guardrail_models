from BO.HeuristicsFilter import HeuristicsFilter
from BO.RequestClassifier import RequestClassifier
from BO.SlmClassifier import SlmClassifier






class RequestRoutingService:
    """ Service pour l'orchestration du routage des requêtes """



    def __init__(self):
        """ Constructeur """
        self.heuristic_filter = HeuristicsFilter()
        self.request_classifier = RequestClassifier()
        self.slm_classifier = SlmClassifier()



    def route_request(self, request):
        """ Requête de routage """
        # Étape 1 : filtre heuristique
        res = self.heuristic_filter.apply_heuristics(request)
        if res:
            return res, "Heuristique"
        # Étape 2 : classificateur ML Embedding
        res = self.request_classifier.apply_classifier(request)
        if res:
            return res, "ML Embedding"
        # Étape 3 : petit LLM distillé
        res = self.slm_classifier.slm_classify(request)
        return res, "Petit LLM"

