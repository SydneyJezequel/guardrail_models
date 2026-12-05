Présentation :
Ce projet met en place une architecture de routage en cascade à plusieurs niveaux 
— allant de filtres heuristiques simples à un petit LLM spécialisé, 
avec une dernière option de secours — pour orienter les requêtes d'intelligence artificielle 
selon leur complexité. Cette méthode hybride permet de réduire significativement 
les coûts (économiques et environnementaux) et la latence pour la majorité des requêtes, 
tout en conservant une bonne évolutivité du système.



Avantages de l'architecture :
* Très économe : La majorité du trafic est traitée par les étapes les moins coûteuses.
* Temps de réponse réduit pour la majorité des requêtes : Elles passent par les étapes 1 ou 2.
* Scalabilité et maintenabilité : Règles métier, embeddings et modèles faciles à modifier via le fichier : parameters.py.



Workflow :
* Étape 1 : Routage Algorithme/Heuristique (règles métier) :
        Traite les cas évidents/rigides (longueur, mots-clés, structure, etc.).
        → Coût d’inférence : Aucun, aucune latence.
* Étape 2 : Embedding + Classificateur (si heuristique n’a rien trouvé) :
        Les requêtes sont transformées en vecteurs et envoyées à un modèle qui les classe selon leur complexité.
        → Coût d'inférence : Minime, latence très faible.
* Étape 3 : Petit SLM fine-tuné (spécialisé) :
        Il répond aux questions les plus pointues sur l'activité de l'entreprise.
        → Coût d'inférence : Plus important mais restreint car on reste sur un SLM.
* Étape 4 (optionnelle) : LLM :
        On peut ajouter ou remplacer le SLM par un LLM si besoin d'une très forte fiabilité.
        → Coût d'inférence : Important.



Commandes python :
- **`python validate_dataset.py entrainement_classifier/data/dataset_augmented_full.csv`** —> Valider le dataset d'entrainement.
- **`python validate_dataset.py tests/evaluation/data/eval_dataset.csv`**                  —> Valider le dataset d'évaluation.

- **`python -m entrainement_classifier.entrainement_final`**        —> Entrainer le classificateur.
- **`python -m entrainement_classifier.finetune_slm_camembert`**    —> Finer tuner le SLM.
- **`python -m tests.evaluation.evaluate_pipeline`**                —> Evaluer l'ensemble des filtres.



Commandes Docker :
- **`open -a Docker`**	                 —> Lancer le daemon Docker
- **`docker info`**	                     —> Vérifier l'activité du Docker daemon

- **`docker build -t mon-app .`**	     —> Build / rebuild le conteneur
- **`docker run -p 5000:5000 mon-app`**  —> Lancer le conteneur

