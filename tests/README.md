# Suite de tests — Routeur de requêtes




## Installation :
```bash
pip install pytest --break-system-packages   # ou dans un venv, sans ce flag
```




## Lancer les tests
Depuis la racine du projet :
```bash
pytest -v
```




Pour ne lancer qu'un fichier :
```bash
pytest tests/test_heuristics_filter.py -v
```




## Ce que la suite couvre :
- **`test_heuristics_filter.py`** — teste `HeuristicsFilter` seul (aucune dépendance externe, tourne dès aujourd'hui) : requêtes SIMPLE/MODEREE/COMPLEXE connues, critères isolés (longueur, points d'interrogation multiples, termes simples), robustesse (chaînes vides, majuscules, texte dégradé, emojis), déterminisme.
- **`test_routing_service.py`** — teste l'orchestration des 3 étages via des mocks (aucun modèle réel requis) : court-circuit correct des étages 2/3 quand l'étage 1 est décisif, cohérence du contrat de retour `(label, provenance)`.




## Bugs déjà détectés par cette suite :
Deux tests sont volontairement conçus pour révéler des bugs présents dans le code fourni :


1. **`TestKnownModerateCascadeBug`** (dans `test_routing_service.py`) — documente que `HeuristicsFilter.route_request()` renvoie toujours une chaîne non vide, donc le `if res:` dans `RequestRoutingService.route_request()` est toujours vrai : les étages 2 (ML) et 3 (SLM) ne sont **jamais** atteints, même pour une requête MODEREE. Ce test passe aujourd'hui (il documente le bug), et échouera une fois corrigé — ce sera le signal de le supprimer.
   **Fix suggéré** : dans `HeuristicsFilter.apply_heuristics`, renvoyer `None` (ou une chaîne vide) quand le résultat serait `"MODEREE"`, pour laisser la cascade décider :
   ```python
   def apply_heuristics(self, request):
       score = self.compute_score(request)
       label = self.route_request(score)
       return label if label != "MODEREE" else None
   ```


2. **`TestSlmClassifierContract`** (dans `test_routing_service.py`) — vérifie que `route_request()` appelle bien `self.slm_classifier.slm_classify(...)` et non `.classify(...)`, qui n'existe pas sur `SlmClassifier`. Ce test **échoue** tant que ce n'est pas corrigé.
   **Fix suggéré** :
   ```python
   res = self.slm_classifier.slm_classify(request)  # au lieu de .classify(request)
   ```


Une fois ces deux corrections faites, retirez les décorateurs `@pytest.mark.xfail` 
sur les tests de `TestDesiredCascadeFallthrough` : ils deviennent alors vos garde-fous 
de non-régression sur la cascade complète.




## Si des tests de `TestKnownCategories` échouent
Ce n'est pas forcément un bug de code : cela peut simplement indiquer que 
`SEUIL_DE_COMPLEXITE`, `SEUIL_DE_SIMPLICITE`, `COMPLEX_QUERY_TERMS`, `SIMPLE_QUERY_TERMS` 
ou `CONNECTORS` dans `config/parameters.py` doivent être ajustés. Le message d'échec affiche 
le score calculé pour chaque requête afin de faciliter ce calibrage.

