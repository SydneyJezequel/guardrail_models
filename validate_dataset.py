"""
Validation rapide d'un dataset SLM/LLM avant entraînement.
Commande pour l'exécuter : python validate_dataset.py chemin/vers/dataset.csv
"""

import csv
import sys
from collections import Counter





# --- Etiquettes à attribuer ---
VALID_LABELS = {"SLM", "LLM"}





# --- Etiquettes à attribuer ---
def validate(path):

    # Récupération des lignes :
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"Lignes lues (hors en-tête) : {len(rows)}")

    # Décompte du nombre d'étiquettes :
    labels = [r["label"] for r in rows]
    counts = Counter(labels)
    print("\nRépartition des labels :")

    # Contrôle des étiquettes :
    for label, count in counts.most_common():
        flag = "" if label in VALID_LABELS else "  <-- INVALIDE"
        print(f"  {label!r} : {count}{flag}")
    invalid = [r for r in rows if r["label"] not in VALID_LABELS]
    if invalid:
        print(f"\n❌ {len(invalid)} ligne(s) avec un label invalide :")
        for r in invalid:
            print(" ", r)
    else:
        print("\n✅ Tous les labels sont valides (SLM/LLM).")

    # Contrôle des doublons  :
    texts = [r["text"] for r in rows]
    dupe_counts = Counter(texts)
    dupes = {t: n for t, n in dupe_counts.items() if n > 1}
    if dupes:
        print(f"\n⚠️  {len(dupes)} texte(s) dupliqué(s) :")
        for t, n in dupes.items():
            print(f"  ({n}x) {t}")
    else:
        print("✅ Aucun texte dupliqué.")

    # Contrôle des lignes vides :
    empty = [r for r in rows if not r["text"].strip()]
    if empty:
        print(f"\n❌ {len(empty)} ligne(s) avec un texte vide.")
    else:
        print("✅ Aucun texte vide.")





if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage : python validate_dataset.py chemin/vers/dataset.csv")
        sys.exit(1)
    validate(sys.argv[1])

