from BO.HeuristicsFilter import HeuristicsFilter
from BO.RequestClassifier import RequestClassifier
from BO.SlmClassifier import SlmClassifier






class RequestRoutingService:
    """ Service pour l'orchestration du routage des requêtes """



    def __init__(self):
        self.heuristic_filter = HeuristicsFilter()
        self.request_classifier = RequestClassifier()
        self.slm_classifier = SlmClassifier()



    def route_request(self, request):
        # Étape 1 : filtre heuristique
        res = self.heuristic_filter.apply_heuristics(request)
        if res:
            return res, "Heuristique"
        # Étape 2 : classificateur ML Embedding
        res = self.request_classifier.apply_classifier(request)
        if res:
            return res, "ML Embedding"
        # Étape 3 : petit LLM distillé
        res = self.slm_classifier.classify(request)
        return res, "Petit LLM"



# ---- Initialisation du service ----
router_service = RequestRoutingService(heuristicFilter, requestClassifier, slm)

# Exemple d'utilisation :
# result, method = router_service.route_request("Optimise l’architecture du code.")
# print(result, method)