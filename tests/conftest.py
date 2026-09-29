"""
Configuration des tests unitaire du routeur.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock
import pytest
import service.RequestRoutingService as service_module
from BO.HeuristicsFilter import HeuristicsFilter





# --- Config - Chargement des emplacements ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))





# --- Méthodes de tests ---

@pytest.fixture
def heuristics_filter():
    """ Instanciation de HeuristicsFilter """
    return HeuristicsFilter()


@pytest.fixture
def patched_service(monkeypatch):
    """
    Teste la LOGIQUE D'ORCHESTRATION (quel étage est appelé,
    dans quel ordre, quelle provenance renvoyée) sans avoir besoin des
    modèles installés (embedding, classificateur, SLM).
    """

    # Construit un RequestRoutingService. -> RequestClassifier et SlmClassifier sont mockés :
    request_classifier_mock = MagicMock(name="RequestClassifierMock")
    slm_classifier_mock = MagicMock(name="SlmClassifierMock")
    monkeypatch.setattr(service_module, "RequestClassifier", lambda: request_classifier_mock)
    monkeypatch.setattr(service_module, "SlmClassifier", lambda: slm_classifier_mock)
    service = service_module.RequestRoutingService()

    # Retourne service, request_classifier_mock, slm_classifier_mock :
    return service, request_classifier_mock, slm_classifier_mock

