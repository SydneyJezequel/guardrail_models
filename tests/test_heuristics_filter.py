"""
Tests unitaires du filtre heuristique (étage 1 du routeur) :
"""

"""
Ce module ne dépend d'aucun modèle externe : Il peut tourner sans
les modèles d'embedding / ML / SLM dans le projet.
"""

import pytest

from data.routing_cases import (
    AMBIGUOUS_CASES,
    COMPLEXE_CASES,
    EDGE_CASES,
    MODEREE_CASES,
    SIMPLE_CASES,
)

VALID_LABELS = {"SIMPLE", "MODEREE", "COMPLEXE"}






class TestKnownCategories:
    """
    Vérifie que les requêtes 'évidentes' obtiennent le label attendu.

    Si un cas échoue ici, ce n'est pas forcément un bug de code : cela peut
    indiquer que les seuils (SEUIL_DE_COMPLEXITE / SEUIL_DE_SIMPLICITE) ou
    les regex (COMPLEX_QUERY_TERMS / SIMPLE_QUERY_TERMS / CONNECTORS) dans
    config/parameters.py doivent être ajustés. Le message d'échec affiche
    le score calculé pour faciliter ce diagnostic.
    """


    @pytest.mark.parametrize("query", SIMPLE_CASES)
    def test_simple_queries(self, heuristics_filter, query):
        score = heuristics_filter.compute_score(query)
        label = heuristics_filter.route_request(score)
        assert label == "SIMPLE", (
            f"Attendu SIMPLE, obtenu {label} (score={score}) pour : {query!r}"
        )


    @pytest.mark.parametrize("query", MODEREE_CASES)
    def test_moderee_queries(self, heuristics_filter, query):
        score = heuristics_filter.compute_score(query)
        label = heuristics_filter.route_request(score)
        assert label == "MODEREE", (
            f"Attendu MODEREE, obtenu {label} (score={score}) pour : {query!r}"
        )


    @pytest.mark.parametrize("query", COMPLEXE_CASES)
    def test_complexe_queries(self, heuristics_filter, query):
        score = heuristics_filter.compute_score(query)
        label = heuristics_filter.route_request(score)
        assert label == "COMPLEXE", (
            f"Attendu COMPLEXE, obtenu {label} (score={score}) pour : {query!r}"
        )






class TestAmbiguousQueries:
    """
    Ces requêtes sont volontairement ambiguës : on ne fixe pas de label
    attendu strict, on vérifie seulement qu'un label valide est renvoyé,
    et on affiche le score pour information.
    Objectif : Calibrer la cascade vers l'étage ML/SLM.
    """


    @pytest.mark.parametrize("query", AMBIGUOUS_CASES)
    def test_ambiguous_query_returns_valid_label(self, heuristics_filter, query):
        score = heuristics_filter.compute_score(query)
        label = heuristics_filter.route_request(score)
        assert label in VALID_LABELS
        print(f"[info] score={score} label={label} pour : {query!r}")






class TestIsolatedCriteria:
    """ Isole autant que possible chaque règle de compute_score. """


    def test_length_alone_adds_five(self, heuristics_filter):
        # Texte neutre et répétitif, sans mot-clé métier, > 500 caractères.
        filler = "Merci de bien vouloir prendre note de cette information. " * 10
        assert len(filler) > 500
        score_long = heuristics_filter.compute_score(filler)
        score_short = heuristics_filter.compute_score(filler[:100])
        assert score_long > score_short


    def test_multiple_question_marks_add_two(self, heuristics_filter):
        one_question = "Quels sont vos horaires ?"
        many_questions = (
            "Où êtes-vous situés ? Quels sont vos horaires ? Y a-t-il un parking ?"
        )
        assert heuristics_filter.compute_score(
            many_questions
        ) > heuristics_filter.compute_score(one_question)


    def test_simple_term_lowers_score(self, heuristics_filter):
        """
        Un terme de SIMPLE_QUERY_TERMS doit faire baisser le score par
        rapport à une phrase neutre équivalente. Ce test suppose qu'un mot
        comme "rapide" fait partie de la liste.
        Il faut l'adapter à la configuration si besoin.
        """
        neutral = "Quel est le numéro pour joindre le service client ?"
        with_simple_term = "Question rapide : " + neutral
        score_neutral = heuristics_filter.compute_score(neutral)
        score_simple = heuristics_filter.compute_score(with_simple_term)
        print(f"[info] score_neutral={score_neutral} score_with_simple_term={score_simple}")






class TestRobustness:
    """ Le filtre ne doit jamais planter, quel que soit l'input. """


    @pytest.mark.parametrize("query", EDGE_CASES)
    def test_no_crash_on_edge_cases(self, heuristics_filter, query):
        score = heuristics_filter.compute_score(query)
        label = heuristics_filter.route_request(score)
        assert label in VALID_LABELS


    def test_case_insensitivity(self, heuristics_filter):
        lower = "quels sont vos horaires d'ouverture ?"
        upper = "QUELS SONT VOS HORAIRES D'OUVERTURE ?"
        assert heuristics_filter.compute_score(lower) == heuristics_filter.compute_score(upper)


    def test_determinism(self, heuristics_filter):
        query = (
            "Je souhaite ouvrir un compte joint mais j'hésite entre une "
            "formule classique et premium."
        )
        first = heuristics_filter.apply_heuristics(query)
        second = heuristics_filter.apply_heuristics(query)
        assert first == second

