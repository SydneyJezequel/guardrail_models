"""
Évaluation bout-en-bout de la cascade de routage (Heuristique -> ML -> SLM).

Objectif :
    1- Mesurer le taux d'erreur de la chaîne complète.
    2- Mesurer, pour chaque étage, sa performance "en situation" (sur les requêtes qu'il traite réellement dans la cascade).
    3- Mesurer, pour chaque étage, sa performance "en isolation" (comme s'il devait tout traiter seul).

IMPORTANT :
- Le dataset utilisé ici doit être un jeu de données d'ÉVALUATION.
  Il doit utilisé doit être différent du dataset d'entrainement.
  (entrainement_classifier/data/dataset_augmented_full.csv).
  Réutiliser le même dataset introduit un biais (data leakage) : Le classifieur serait
  évalué sur des exemples qu'il a déjà vus à l'entraînement. Cela gonflerait
  ses métriques par rapport à sa vraie performance.
"""

import csv
import os
import sys
from collections import Counter, defaultdict





# --- Config - Chargement des emplacements ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(BASE_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from service.RequestRoutingService import RequestRoutingService
EVAL_DATASET_PATH = os.path.join(BASE_DIR, 'data', 'eval_dataset.csv')





# --- Etiquettes à attribuer ---
VALID_LABELS = ["SLM", "LLM"]





# --- Méthodes de tests ---

def load_eval_dataset(path):
    """ Chargement du daset d'évaluation """
    texts, labels = [], []
    with open(path, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            texts.append(row['text'])
            labels.append(row['label'])
    return texts, labels



def print_confusion_matrix(y_true, y_pred, labels, title):
    """ Affichage de la matrice de confusion """
    print(f"\n{title}")
    cm = {t: {p: 0 for p in labels} for t in labels}
    for true_label, pred_label in zip(y_true, y_pred):
        if pred_label not in labels:
            continue
        cm[true_label][pred_label] += 1
    header = "              " + "  ".join(f"pred_{l}" for l in labels)
    print(header)
    for true_label in labels:
        row_str = "  ".join(f"{cm[true_label][p]:>7}" for p in labels)
        print(f"true_{true_label:<8} {row_str}")



def print_classification_report(y_true, y_pred, labels):
    """ Reporting de la classification """
    print(f"\n{'Label':<8} {'Precision':>10} {'Recall':>10} {'F1':>8} {'Support':>8}")
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        support = sum(1 for t in y_true if t == label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        print(f"{label:<8} {precision:>10.3f} {recall:>10.3f} {f1:>8.3f} {support:>8}")



def evaluate_end_to_end(texts, y_true, service):
    """ Envoi des requêtes dans la cascade complète """
    y_pred, provenances = [], []
    for text in texts:
        label, provenance = service.route_request(text)
        y_pred.append(label)
        provenances.append(provenance)
    return y_pred, provenances



def evaluate_stage_in_situ(texts, y_true, provenances, y_pred, stage_name):
    """ Performance d'un étage sur les requêtes qu'il a routé dans la cascade. """
    idx = [i for i, p in enumerate(provenances) if p == stage_name]
    if not idx:
        return None, None, 0
    stage_true = [y_true[i] for i in idx]
    stage_pred = [y_pred[i] for i in idx]
    accuracy = sum(1 for t, p in zip(stage_true, stage_pred) if t == p) / len(idx)
    return stage_true, stage_pred, accuracy, len(idx)



def evaluate_stage_isolated(texts, y_true, predict_fn, label_map=None):
    """
    Performance d'un étage "en isolation". L'étage tourne sur tout le dataset, indépendamment de la cascade.
    Retourne  "SLM", "LLM" ou None (pas de décision).
    """
    y_pred = []
    n_no_decision = 0
    for text in texts:
        pred = predict_fn(text)
        if label_map is not None:
            pred = label_map.get(pred, pred)
        if pred is None:
            n_no_decision += 1
        y_pred.append(pred)
    # L'accuracy est calculé sur les cas où l'étage a rendu une décision :
    decided = [(t, p) for t, p in zip(y_true, y_pred) if p is not None]
    accuracy = (
        sum(1 for t, p in decided if t == p) / len(decided) if decided else None
    )
    return y_pred, accuracy, n_no_decision



def main():
    """ Exécution du script """

    texts, y_true = load_eval_dataset(EVAL_DATASET_PATH)
    n_total = len(texts)
    counts = Counter(y_true)

    # Détail du dataset :
    print(f"Taille du dataset d'évaluation : {n_total} exemples")
    for label, count in counts.most_common():
        print(f"  - {label} : {count} exemples ({count / n_total * 100:.1f}%)")

    # Initialisation de la cascade (sans mocks) :
    service = RequestRoutingService()


    # =========================================================
    # 1. Évaluation GLOBALE (bout-en-bout, cascade complète)
    # =========================================================
    y_pred, provenances = evaluate_end_to_end(texts, y_true, service)

    global_accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n_total
    global_error_rate = 1 - global_accuracy

    print("\n" + "=" * 60)
    print("RÉSULTATS GLOBAUX (chaîne complète)")
    print("=" * 60)
    print(f"Accuracy globale : {global_accuracy:.3f}")
    print(f"Taux d'erreur global : {global_error_rate:.3f}")

    print_confusion_matrix(y_true, y_pred, VALID_LABELS, "Matrice de confusion globale :")
    print_classification_report(y_true, y_pred, VALID_LABELS)

    # Répartition du trafic entre étages :
    provenance_counts = Counter(provenances)
    print("\nRépartition du trafic entre étages :")
    for stage, count in provenance_counts.most_common():
        print(f"  - {stage} : {count} requêtes ({count / n_total * 100:.1f}%)")

    # Diagnostic détaillé des erreurs (texte + score heuristique) :
    print("\n" + "=" * 60)
    print("DIAGNOSTIC DES ERREURS")
    print("=" * 60)
    misclassified = [
        (text, true, pred, prov)
        for text, true, pred, prov in zip(texts, y_true, y_pred, provenances)
        if true != pred
    ]
    if not misclassified:
        print("Aucune erreur.")
    for text, true, pred, prov in misclassified:
        score = service.heuristic_filter.compute_score(text)
        print(f"\n  Vrai label : {true}  |  Prédit : {pred}  |  Étage : {prov}  |  Score heuristique : {score}")
        print(f"  Texte : {text}")


    # =========================================================
    # 2. Performance de chaque étage "EN SITUATION" (dans la cascade)
    # =========================================================
    print("\n" + "=" * 60)
    print("PERFORMANCE PAR ÉTAGE — EN SITUATION (dans la cascade)")
    print("=" * 60)

    for stage_name in ["Heuristique", "ML Embedding", "Petit LLM"]:
        result = evaluate_stage_in_situ(texts, y_true, provenances, y_pred, stage_name)
        if result[0] is None:
            print(f"\n{stage_name} : aucune requête traitée par cet étage.")
            continue
        stage_true, stage_pred, accuracy, n = result
        print(f"\n{stage_name} : {n} requêtes traitées ({n / n_total * 100:.1f}% du trafic)")
        print(f"  Accuracy en situation : {accuracy:.3f}")
        print_confusion_matrix(stage_true, stage_pred, VALID_LABELS,
                                f"  Matrice de confusion ({stage_name}, en situation) :")


    # =========================================================
    # 3. Performance de chaque étage "EN ISOLATION" (tout le dataset)
    # =========================================================
    print("\n" + "=" * 60)
    print("PERFORMANCE PAR ÉTAGE — EN ISOLATION (sur 100% du dataset)")
    print("=" * 60)

    # Étage 1 : Heuristique :
    def heuristic_predict(text):
        return service.heuristic_filter.apply_heuristics(text)

    h_pred, h_acc, h_no_decision = evaluate_stage_isolated(texts, y_true, heuristic_predict)
    print(f"\nHeuristique (en isolation) :")
    print(f"  Décisions rendues : {n_total - h_no_decision}/{n_total} "
          f"({h_no_decision} cas MODEREE -> pas de décision)")
    if h_acc is not None:
        print(f"  Accuracy (sur les cas décidés) : {h_acc:.3f}")
        decided_true = [t for t, p in zip(y_true, h_pred) if p is not None]
        decided_pred = [p for p in h_pred if p is not None]
        print_confusion_matrix(decided_true, decided_pred, VALID_LABELS,
                                "  Matrice de confusion (Heuristique, en isolation) :")

    # Étage 2 : Classificateur ML :
    def ml_predict(text):
        return service.request_classifier.apply_classifier(text)

    ml_pred, ml_acc, ml_no_decision = evaluate_stage_isolated(texts, y_true, ml_predict)
    print(f"\nML Embedding (en isolation) :")
    print(f"  Décisions rendues : {n_total - ml_no_decision}/{n_total} "
          f"({ml_no_decision} cas sous le seuil de confiance -> pas de décision)")
    if ml_acc is not None:
        print(f"  Accuracy (sur les cas décidés) : {ml_acc:.3f}")
        decided_true = [t for t, p in zip(y_true, ml_pred) if p is not None]
        decided_pred = [p for p in ml_pred if p is not None]
        print_confusion_matrix(decided_true, decided_pred, VALID_LABELS,
                                "  Matrice de confusion (ML Embedding, en isolation) :")

    # Étage 3 : SLM (fine-tuné) :
    def slm_predict(text):
        return service.slm_classifier.slm_classify(text)

    slm_pred, slm_acc, slm_no_decision = evaluate_stage_isolated(texts, y_true, slm_predict)
    print(f"\nPetit LLM (en isolation) :")
    print(f"  Décisions rendues : {n_total - slm_no_decision}/{n_total}")
    if slm_acc is not None:
        print(f"  Accuracy (sur les cas décidés) : {slm_acc:.3f}")
        decided_true = [t for t, p in zip(y_true, slm_pred) if p is not None]
        decided_pred = [p for p in slm_pred if p is not None]
        print_confusion_matrix(decided_true, decided_pred, VALID_LABELS,
                                "  Matrice de confusion (Petit LLM, en isolation) :")





if __name__ == "__main__":
    main()

