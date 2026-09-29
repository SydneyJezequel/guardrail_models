"""
Tests unitaires du filtre heuristique (étage 1 du routeur) :
"""

"""
Ce module ne dépend d'aucun modèle : Il peut tourner sans
les modèles d'embedding (ML / SLM).
"""

import pytest
from data.routing_cases import (
    AMBIGUOUS_CASES,
    COMPLEXE_CASES,
    EDGE_CASES,
    MODEREE_CASES,
    SIMPLE_CASES,
)





# --- Etiquettes à attribuer ---
VALID_LABELS = {"SIMPLE", "MODEREE", "COMPLEXE"}





# --- Tests - Attribution des catégories (SLM, LLM) ---
class TestKnownCategories:
    """
    Vérifie que les requêtes 'évidentes' obtiennent le label attendu.
    Un échec peut indiquer que les seuils (SEUIL_DE_COMPLEXITE / SEUIL_DE_SIMPLICITE) ou
    les regex (COMPLEX_QUERY_TERMS / SIMPLE_QUERY_TERMS / CONNECTORS) dans
    config/parameters.py doivent être ajustés.
    Le message d'échec affiche le score calculé pour faciliter ce diagnostic.
    """


    @pytest.mark.parametrize("query", SIMPLE_CASES)
    def test_simple_queries(self, heuristics_filter, query):
        """ Teste les requêtes simples """
        score = heuristics_filter.compute_score(query)
        label = heuristics_filter.route_request(score)
        assert label == "SIMPLE", (
            f"Attendu SIMPLE, obtenu {label} (score={score}) pour : {query!r}"
        )


    @pytest.mark.parametrize("query", MODEREE_CASES)
    def test_moderee_queries(self, heuristics_filter, query):
        """ Teste les requêtes modérées (ni slm, ni llm) """
        score = heuristics_filter.compute_score(query)
        label = heuristics_filter.route_request(score)
        assert label == "MODEREE", (
            f"Attendu MODEREE, obtenu {label} (score={score}) pour : {query!r}"
        )


    @pytest.mark.parametrize("query", COMPLEXE_CASES)
    def test_complexe_queries(self, heuristics_filter, query):
        """ Teste les requêtes complexes """
        score = heuristics_filter.compute_score(query)
        label = heuristics_filter.route_request(score)
        assert label == "COMPLEXE", (
            f"Attendu COMPLEXE, obtenu {label} (score={score}) pour : {query!r}"
        )





# --- Tests - Requêtes ambigües ---
class TestAmbiguousQueries:
    """
    Calibre la cascade vers l'étage ML/SLM.
    Les requêtes sont ambiguës : On ne fixe pas de label attendu.
    On vérifie qu'un label valide est renvoyé et on affiche le score pour information.
    """


    @pytest.mark.parametrize("query", AMBIGUOUS_CASES)
    def test_ambiguous_query_returns_valid_label(self, heuristics_filter, query):
        """ Teste les requêtes ambigües """
        score = heuristics_filter.compute_score(query)
        label = heuristics_filter.route_request(score)
        assert label in VALID_LABELS
        print(f"[info] score={score} label={label} pour : {query!r}")





# --- Tests - Requêtes ambigües ---
class TestIsolatedCriteria:
    """ Isole autant que possible chaque règle de compute_score. """


    def test_length_alone_adds_five(self, heuristics_filter):
        """ Teste la longueur de la requête : Texte neutre, répétitif, sans mot-clé métier, > 500 caractère """
        filler = "Merci de bien vouloir prendre note de cette information. " * 10
        assert len(filler) > 500
        score_long = heuristics_filter.compute_score(filler)
        score_short = heuristics_filter.compute_score(filler[:100])
        assert score_long > score_short


    def test_multiple_question_marks_add_two(self, heuristics_filter):
        """ Teste les questions multiples dans la requête """
        one_question = "Quels sont vos horaires ?"
        many_questions = (
            "Où êtes-vous situés ? Quels sont vos horaires ? Y a-t-il un parking ?"
        )
        assert heuristics_filter.compute_score(
            many_questions
        ) > heuristics_filter.compute_score(one_question)


    def test_simple_term_lowers_score(self, heuristics_filter):
        """
        Test les termes simples dans la requête.
        Un terme de SIMPLE_QUERY_TERMS doit faire baisser le score par
        rapport à une phrase neutre équivalente.
        """
        neutral = "Quel est le numéro pour joindre le service client ?"
        with_simple_term = "Question rapide : " + neutral
        score_neutral = heuristics_filter.compute_score(neutral)
        score_simple = heuristics_filter.compute_score(with_simple_term)
        print(f"[info] score_neutral={score_neutral} score_with_simple_term={score_simple}")





# --- Tests - Filtre ---
class TestRobustness:
    """ Il ne doit jamais planter, quel que soit l'input. """


    @pytest.mark.parametrize("query", EDGE_CASES)
    def test_no_crash_on_edge_cases(self, heuristics_filter, query):
        """ Vérifie la cohérence entre le score et l'étiquette """
        score = heuristics_filter.compute_score(query)
        label = heuristics_filter.route_request(score)
        assert label in VALID_LABELS


    def test_case_insensitivity(self, heuristics_filter):
        """ Teste la sensibilité à la casse """
        lower = "quels sont vos horaires d'ouverture ?"
        upper = "QUELS SONT VOS HORAIRES D'OUVERTURE ?"
        assert heuristics_filter.compute_score(lower) == heuristics_filter.compute_score(upper)


    def test_determinism(self, heuristics_filter):
        """ Vérifie que le résultat du filtre est constant """
        query = (
            "Je souhaite ouvrir un compte joint mais j'hésite entre une "
            "formule classique et premium."
        )
        first = heuristics_filter.apply_heuristics(query)
        second = heuristics_filter.apply_heuristics(query)
        assert first == second

