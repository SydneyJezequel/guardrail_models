"""
Fine-tuning de CamemBERT-base pour la classer les requêtes -> SLM / LLM.
"""

import os
import csv
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import torch
from torch.utils.data import Dataset
import shutil
from transformers import (
    CamembertTokenizerFast,
    CamembertForSequenceClassification,
    Trainer,
    TrainingArguments,
)





# --- Config - Chargement des emplacements ---
BASE_MODEL_NAME = "camembert-base"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "data", "dataset_augmented_full.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "models", "slm_camembert")
os.makedirs(OUTPUT_DIR, exist_ok=True)
METADATA_PATH = os.path.join(OUTPUT_DIR, "metadata.json")
RANDOM_STATE = 42





# --- Manipulation du dataset ---
class TextClassificationDataset(Dataset):
    """ Classe pour manipuler le dataset"""


    def __init__(self, encodings, labels):
        """ Constructeur """
        self.encodings = encodings
        self.labels = labels


    def __getitem__(self, idx):
        """ Récupération des items """
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


    def __len__(self):
        """ Longueur des labels """
        return len(self.labels)





# --- ---
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}





# --- Exécution du Fine-Tuning ---
def main():


    # --- Chargement des données ---
    texts, labels = [], []
    with open(DATASET_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(row["text"])
            labels.append(row["label"])
    classes = sorted(set(labels))
    label2id = {label: i for i, label in enumerate(classes)}
    id2label = {i: label for label, i in label2id.items()}
    y = [label2id[label] for label in labels]
    print(f"Taille du dataset : {len(texts)} exemples")
    print(f"Classes : {classes}")


    # --- Split train / validation (stratifié) ---
    X_train, X_val, y_train, y_val = train_test_split(
        texts, y,
        test_size=0.15,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(f"Split : {len(X_train)} train / {len(X_val)} validation\n")


    # --- Tokenisation des données ---
    tokenizer = CamembertTokenizerFast.from_pretrained(BASE_MODEL_NAME)
    train_encodings = tokenizer(X_train, truncation=True, padding=True, max_length=256)
    val_encodings = tokenizer(X_val, truncation=True, padding=True, max_length=256)
    train_dataset = TextClassificationDataset(train_encodings, y_train)
    val_dataset = TextClassificationDataset(val_encodings, y_val)


    # --- Initialisation du modèle ---
    model = CamembertForSequenceClassification.from_pretrained(
        BASE_MODEL_NAME,
        num_labels=len(classes),
        id2label=id2label,
        label2id=label2id,
    )


    # --- Configuration et exécution de l'entraînement ---
    # Paramètres :
    training_args = TrainingArguments(
        output_dir=os.path.join(BASE_DIR, "checkpoints_tmp"),
        num_train_epochs=8,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=10,
        report_to=[],  # désactive wandb/mlflow etc.
    )
    # Configuration :
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )
    # Exécution :
    trainer.train()


    # --- Évaluation finale sur le dataset de validation ---
    print("\n=== Évaluation finale (validation) ===")
    eval_results = trainer.evaluate()
    for k, v in eval_results.items():
        print(f"  {k} : {v:.3f}" if isinstance(v, float) else f"  {k} : {v}")
    val_preds = np.argmax(trainer.predict(val_dataset).predictions, axis=-1)
    cm = confusion_matrix(y_val, val_preds)
    print("\nMatrice de confusion (validation) :")
    print(f"              pred_{classes[0]}  pred_{classes[1]}")
    print(f"true_{classes[0]:<8} {cm[0][0]:>7}  {cm[0][1]:>7}")
    print(f"true_{classes[1]:<8} {cm[1][0]:>7}  {cm[1][1]:>7}")


    # --- Sauvegarde du modèle final (tokenizer + poids) ---
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nModèle sauvegardé : {OUTPUT_DIR}")


    # --- Métadonnées ---
    metadata = {
        "base_model": BASE_MODEL_NAME,
        "classes": classes,
        "label2id": label2id,
        "n_train_examples": len(X_train),
        "n_val_examples": len(X_val),
        "val_metrics": {k: v for k, v in eval_results.items() if isinstance(v, (int, float))},
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"Métadonnées sauvegardées : {METADATA_PATH}")


    # --- Nettoyage des checkpoints intermédiaires (on ne garde que le modèle final) ---
    checkpoints_dir = os.path.join(BASE_DIR, "checkpoints_tmp")
    if os.path.exists(checkpoints_dir):
        shutil.rmtree(checkpoints_dir)





if __name__ == "__main__":
    main()

