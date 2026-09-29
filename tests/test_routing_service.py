"""
Tests d'orchestration de RequestRoutingService (cascade des 3 étages).
"""

"""
Prérequis : voir tests/conftest.py et tests/README.md.
"""

"""
Ces tests utilisent des mocks pour RequestClassifier et SlmClassifier : Ils
valident la LOGIQUE de routage. Ils ne valident pas la qualité des modèles ML/SLM.
"""

import inspect
import pytest
from data.routing_cases import COMPLEXE_CASES, MODEREE_CASES, SIMPLE_CASES
import service.RequestRoutingService as service_module





class TestCascadeShortCircuit:
    """ Un label décisif à un étage ne doit jamais déclencher les étages suivants. """


    @pytest.mark.parametrize("query", SIMPLE_CASES[:3])
    def test_simple_short_circuits_at_heuristic(self, patched_service, query):
        """ Teste le filtre Heuristique sur une requête simple -> La cascade s'arrête si étiquette assignée """
        service, ml_mock, slm_mock = patched_service
        label, provenance = service.route_request(query)
        assert provenance == "Heuristique"
        ml_mock.apply_classifier.assert_not_called()
        slm_mock.slm_classify.assert_not_called()


    @pytest.mark.parametrize("query", COMPLEXE_CASES[:3])
    def test_complexe_short_circuits_at_heuristic(self, patched_service, query):
        """ Teste le filtre Heuristique sur une requête complexe -> La cascade s'arrête si étiquette assignée """
        service, ml_mock, slm_mock = patched_service
        label, provenance = service.route_request(query)
        assert provenance == "Heuristique"
        ml_mock.apply_classifier.assert_not_called()






class TestKnownModerateCascadeBug:
    """
    BUG CONNU : HeuristicsFilter.route_request() renvoie toujours une
    chaîne non vide ("SIMPLE" / "MODEREE" / "COMPLEXE"). Dans
    RequestRoutingService.route_request(), le test `if res:` est
    TOUJOURS vrai, même pour "MODEREE".
    La cascade ne descend donc jamais vers l'étage 2 (ML) ni l'étage 3 (SLM),
    quelle que soit la requête.

    Ce test documente le comportement ACTUEL.
    Une fois le bug corrigé, il échouera : Ce sera le signal qu'il faut le
    supprimer et activer les tests de TestDesiredCascadeFallthrough ci-dessous.
    """


    @pytest.mark.parametrize("query", MODEREE_CASES[:3])
    def test_moderee_incorrectly_stops_at_heuristic_today(self, patched_service, query):
        """ Contrôle le bug identifié """
        service, ml_mock, slm_mock = patched_service
        label, provenance = service.route_request(query)
        assert label == "MODEREE"
        assert provenance == "Heuristique"
        ml_mock.apply_classifier.assert_not_called()






class TestDesiredCascadeFallthrough:
    """
    Comportement CIBLE une fois le bug ci-dessus corrigé : une requête
    MODEREE à l'étage 1 doit être renvoyée à l'étage 2 (ML), et si le ML
    n'est pas assez confiant (retourne None), à l'étage 3 (SLM).

    Ces tests échoueront tant que le bug n'est pas
    corrigé, sans faire échouer la suite du tests globale.

    Une fois le bug corrigé, retirer le décorateur xfail :
    ces tests deviennent alors des garde-fous de non-régression.
    """


    @pytest.mark.xfail(reason="Bug connu : MODEREE court-circuite toujours à l'étage 1", strict=False)
    def test_moderee_falls_through_to_ml(self, patched_service):
        """ Vérifie qu'un cas MODEREE est bien traité par l'étage ML (embeddings). """
        service, ml_mock, slm_mock = patched_service
        ml_mock.apply_classifier.return_value = "MODEREE"
        label, provenance = service.route_request(MODEREE_CASES[0])
        ml_mock.apply_classifier.assert_called_once()
        assert provenance == "ML Embedding"
        assert label == "MODEREE"


    @pytest.mark.xfail(reason="Bug connu : MODEREE court-circuite toujours à l'étage 1", strict=False)
    def test_ml_unconfident_falls_through_to_slm(self, patched_service):
        """ Vérifie qu'un cas MODEREE est escaladé vers le petit LLM quand le ML n'est pas confiant. """
        service, ml_mock, slm_mock = patched_service
        ml_mock.apply_classifier.return_value = None  # confiance insuffisante
        slm_mock.slm_classify.return_value = "COMPLEXE"
        label, provenance = service.route_request(MODEREE_CASES[0])
        slm_mock.slm_classify.assert_called_once()
        assert provenance == "Petit LLM"
        assert label == "COMPLEXE"





class TestSlmClassifierContract:
    """
    Détecte un second bug, indépendant du premier : route_request()
    appelle `self.slm_classifier.classify(...)`, alors que SlmClassifier ne
    définit que `.slm_classify(...)`. Ce test lit le code source pour le
    vérifier statiquement, sans dépendre de la cascade.
    """


    def test_orchestrator_calls_existing_slm_method(self):
        """ Vérifie que l'orchestrateur appelle la bonne méthode du petit LLM. """
        source = inspect.getsource(service_module.RequestRoutingService.route_request)
        assert "slm_classifier.slm_classify(" in source, (
            "route_request() doit appeler self.slm_classifier.slm_classify(...) "
            "et non .classify(...), qui n'existe pas sur SlmClassifier."
        )





class TestReturnContract:
    """ route_request doit toujours renvoyer un tuple (label, provenance). """


    @pytest.mark.parametrize("query", SIMPLE_CASES[:2] + COMPLEXE_CASES[:2])
    def test_returns_tuple_of_two(self, patched_service, query):
        """  """
        service, _, _ = patched_service
        result = service.route_request(query)
        assert isinstance(result, tuple)
        assert len(result) == 2
        label, provenance = result
        assert isinstance(label, str)
        assert provenance in {"Heuristique", "ML Embedding", "Petit LLM"}

