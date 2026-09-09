import re
from config.parameters import SEUIL_DE_COMPLEXITE, SEUIL_DE_SIMPLICITE, COMPLEX_QUERY_TERMS, SIMPLE_QUERY_TERMS, CONNECTORS






class HeuristicsFilter:
    """ Filtre Heuristique """



    def __init__(self):
        """ Constructeur """
        self.complex_query_terms = COMPLEX_QUERY_TERMS
        self.simple_query_terms = SIMPLE_QUERY_TERMS
        self.connectors = CONNECTORS
        self.seuil_de_complexite = SEUIL_DE_COMPLEXITE
        self.seuil_de_simplicite = SEUIL_DE_SIMPLICITE



    def compute_score(self, request):
        """ Calcul du score de routage """
        score = 0
        if len(request) > 500:
            score += 5
        if re.search(self.complex_query_terms, request, re.IGNORECASE):
            score += 3
        if re.search(self.connectors, request, re.IGNORECASE):
            score += 1
        if request.count("?") > 1:
            score += 2
        if re.search(self.simple_query_terms, request, re.IGNORECASE):
            score -= 2
        return score



    def route_request(self, score):
        """ Routage des requêtes """
        if score >= self.seuil_de_complexite:
            return "COMPLEXE"
        elif score <= self.seuil_de_simplicite:
            return "SIMPLE"
        else:
            return "MODEREE"



    def apply_heuristics(self, request):
        """ Application du filtre heuristique """
        score = self.compute_score(request)
        return self.route_request(score)

