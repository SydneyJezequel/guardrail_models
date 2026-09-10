"""
Configuration des tests du routeur :
- Installer pytest : pip install pytest
- Lancer les tests depuis la racine du projet : pytest
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock
import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


@pytest.fixture
def heuristics_filter():
    """Instance réelle de HeuristicsFilter."""
    from BO.HeuristicsFilter import HeuristicsFilter
    return HeuristicsFilter()


@pytest.fixture
def patched_service(monkeypatch):
    """
    Construit un RequestRoutingService, mais les dépendances
    RequestClassifier et SlmClassifier sont remplacées par des mocks.

    Objectif : Tester la LOGIQUE D'ORCHESTRATION (quel étage est appelé,
    dans quel ordre, quelle provenance renvoyée) sans avoir besoin des
    modèles installés (embedding, classificateur, SLM).

    Retourne un tuple (service, request_classifier_mock, slm_classifier_mock)
    pour configurer/inspecter les mocks dans chaque test.
    """
    import service.RequestRoutingService as service_module

    request_classifier_mock = MagicMock(name="RequestClassifierMock")
    slm_classifier_mock = MagicMock(name="SlmClassifierMock")
    monkeypatch.setattr(service_module, "RequestClassifier", lambda: request_classifier_mock)
    monkeypatch.setattr(service_module, "SlmClassifier", lambda: slm_classifier_mock)
    service = service_module.RequestRoutingService()

    return service, request_classifier_mock, slm_classifier_mock

