"""
train.py - Pipeline complet de fine-tuning BERT pour la classification de plots
de films par origine/ethnie (wiki_movie_plots_deduped.csv).

Usage :
    python train.py

Le script gère :
  - Chargement et nettoyage du dataset
  - Encodage des labels
  - Split stratifié train / val 80/20
  - Entraînement manuelle en PyTorch (sans Trainer HuggingFace)
  - Sauvegarde du meilleur modèle (best val_loss)
  - Visualisations : courbes d'apprentissage + matrice de confusion
"""

import os
import json
import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

from dataset import MoviePlotDataset
from model import load_model_and_tokenizer, save_model
from utils import set_seed, compute_metrics, plot_learning_curves, plot_confusion_matrix


# ---------------------------------------------------------------------------
# Hyperparamètres
# ---------------------------------------------------------------------------

CONFIG = {
    "model_name": "bert-base-uncased",
    "max_length": 256,        # Justification : médiane ≈ 284 tokens → 256 couvre ~50 % des exemples
    "batch_size": 16,         # 16 pour rester dans la VRAM d'un T4 (16 GB)
    "epochs": 4,              # BERT converge vite ; 4 epochs = bon compromis
    "learning_rate": 3e-5,    # Dans la plage recommandée [2e-5, 5e-5]
    "weight_decay": 0.01,     # Régularisation L2 via AdamW
    "warmup_ratio": 0.1,      # 10 % des steps pour le warmup du scheduler
    "min_class_count": 50,    # Supprimer les classes avec moins de N exemples
    "val_split": 0.2,
    "seed": 42,
    "data_path": "data/wiki_movie_plots_deduped.csv",
    "checkpoint_dir": "checkpoints",
    "figures_dir": "figures",
    "label_encoder_path": "checkpoints/label_encoder.json",
}


# ---------------------------------------------------------------------------
# Chargement et préparation du dataset
# ---------------------------------------------------------------------------

def load_and_prepare_data(
    data_path: str,
    min_class_count: int = 50,
) -> Tuple[pd.DataFrame, LabelEncoder, List[str]]:
    """
    Charge le CSV, filtre les classes trop rares, encode les labels.

    Stratégie face au déséquilibre (American = ~50 %) :
    - On conserve toutes les classes avec ≥ min_class_count exemples.
    - On utilise le F1-macro comme métrique principale pour pénaliser
      les classes minoritaires.

    Args:
        data_path (str): Chemin vers le fichier CSV.
        min_class_count (int): Seuil minimum d'exemples par classe.

    Returns:
        Tuple (DataFrame nettoyé, LabelEncoder ajusté, liste des noms de classes).
    """
    print(f"[data] Chargement de {data_path}...")
    df = pd.read_csv(data_path)

    # Sélection et nettoyage des colonnes utiles
    df = df[["Plot", "Origin/Ethnicity"]].dropna()
    df.columns = ["Plot", "Origin/Ethnicity"]
    df["Plot"] = df["Plot"].astype(str).str.strip()
    df = df[df["Plot"].str.len() > 10]  # Supprimer les plots vides

    # Statistiques avant filtrage
    print(f"[data] Dataset brut : {len(df):,} exemples, {df['Origin/Ethnicity'].nunique()} classes")

    # Filtrage des classes trop petites
    counts = df["Origin/Ethnicity"].value_counts()
    valid_classes = counts[counts >= min_class_count].index.tolist()
    df = df[df["Origin/Ethnicity"].isin(valid_classes)].reset_index(drop=True)
    print(f"[data] Après filtrage (≥{min_class_count} ex.) : {len(df):,} exemples, {len(valid_classes)} classes")
    print(f"[data] Classes retenues : {valid_classes}")

    # Distribution
    print("\n[data] Distribution des classes :")
    print(df["Origin/Ethnicity"].value_counts().to_string())

    # Encodage des labels
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["Origin/Ethnicity"])
    label_names = le.classes_.tolist()

    # Affichage de 5 exemples
    print("\n[data] 5 exemples :")
    sample = df[["Plot", "Origin/Ethnicity"]].sample(5, random_state=42)
    for _, row in sample.iterrows():
        print(f"  [{row['Origin/Ethnicity']}] {row['Plot'][:120]}...")

    return df, le, label_names


# ---------------------------------------------------------------------------
# Boucles d'entraînement et d'évaluation
# ---------------------------------------------------------------------------

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    scheduler,
    device: torch.device,
    criterion: nn.Module,
) -> Tuple[float, float]:
    """
    Effectue une epoch d'entraînement complète.

    Args:
        model: Modèle BERT.
        loader: DataLoader d'entraînement.
        optimizer: AdamW.
        scheduler: Scheduler linéaire avec warmup.
        device: Dispositif (cpu/cuda).
        criterion: Fonction de loss (CrossEntropyLoss).

    Returns:
        Tuple (loss_moyenne, accuracy) sur l'epoch.
    """
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    progress = tqdm(loader, desc="  [train]", leave=False)

    for batch in progress:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        # Forward pass — on utilise les logits de BertForSequenceClassification
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits                   # (batch_size, num_labels)

        loss = criterion(logits, labels)
        loss.backward()

        # Clipping du gradient pour stabiliser le fine-tuning de BERT
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

        progress.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    metrics = compute_metrics(all_labels, all_preds)
    return avg_loss, metrics["accuracy"]


def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    label_names: List[str] = None,
    verbose: bool = False,
) -> Tuple[float, float, float, List[int], List[int]]:
    """
    Évalue le modèle sur un DataLoader sans calculer les gradients.

    Args:
        model: Modèle BERT.
        loader: DataLoader de validation.
        device: Dispositif (cpu/cuda).
        criterion: Fonction de loss.
        label_names: Noms des classes pour le rapport textuel (optionnel).
        verbose: Afficher le classification_report si True.

    Returns:
        Tuple (val_loss, val_accuracy, val_f1_macro, y_true, y_pred).
    """
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    progress = tqdm(loader, desc="  [eval] ", leave=False)

    with torch.no_grad():
        for batch in progress:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            loss = criterion(logits, labels)
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    metrics = compute_metrics(
        all_labels,
        all_preds,
        label_names=label_names if verbose else None,
    )

    return avg_loss, metrics["accuracy"], metrics["f1_macro"], all_labels, all_preds


# ---------------------------------------------------------------------------
# Boucle principale d'entraînement
# ---------------------------------------------------------------------------

def train(config: Dict) -> None:
    """
    Orchestre l'ensemble du pipeline : données → modèle → entraînement → évaluation.

    Args:
        config (dict): Dictionnaire d'hyperparamètres.
    """
    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Dispositif : {device}")

    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    os.makedirs(config["figures_dir"], exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Données
    # ------------------------------------------------------------------
    df, le, label_names = load_and_prepare_data(
        config["data_path"],
        min_class_count=config["min_class_count"],
    )
    num_labels = len(label_names)

    # Sauvegarde de l'encodeur de labels pour la démo Gradio
    with open(config["label_encoder_path"], "w") as f:
        json.dump(label_names, f, ensure_ascii=False, indent=2)
    print(f"[train] Label encoder sauvegardé → {config['label_encoder_path']}")

    # Split stratifié 80/20
    train_df, val_df = train_test_split(
        df,
        test_size=config["val_split"],
        stratify=df["label"],
        random_state=config["seed"],
    )
    print(f"[train] Split → train : {len(train_df):,} | val : {len(val_df):,}")

    # ------------------------------------------------------------------
    # 2. Modèle & Tokenizer
    # ------------------------------------------------------------------
    model, tokenizer = load_model_and_tokenizer(num_labels, config["model_name"], device)

    # ------------------------------------------------------------------
    # 3. Datasets & DataLoaders
    # ------------------------------------------------------------------
    train_dataset = MoviePlotDataset(train_df.reset_index(drop=True), tokenizer, config["max_length"])
    val_dataset = MoviePlotDataset(val_df.reset_index(drop=True), tokenizer, config["max_length"])

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=True if device.type == "cuda" else False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"] * 2,  # Pas de backward → batch plus grand
        shuffle=False,
        num_workers=2,
        pin_memory=True if device.type == "cuda" else False,
    )

    # ------------------------------------------------------------------
    # 4. Optimiseur, Loss, Scheduler
    # ------------------------------------------------------------------
    optimizer = AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    criterion = nn.CrossEntropyLoss()

    total_steps = len(train_loader) * config["epochs"]
    warmup_steps = int(total_steps * config["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(f"[train] Steps totaux : {total_steps} | Warmup : {warmup_steps}")

    # ------------------------------------------------------------------
    # 5. Boucle d'entraînement
    # ------------------------------------------------------------------
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "val_f1": [],
        "learning_rate": [],
    }

    best_val_loss = float("inf")
    best_model_path = os.path.join(config["checkpoint_dir"], "best_model.pt")

    for epoch in range(1, config["epochs"] + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{config['epochs']}  |  LR : {current_lr:.2e}")
        print(f"{'='*60}")

        # --- Entraînement ---
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, device, criterion)

        # --- Validation ---
        verbose_last_epoch = (epoch == config["epochs"])
        val_loss, val_acc, val_f1, y_true, y_pred = eval_epoch(
            model, val_loader, device, criterion,
            label_names=label_names,
            verbose=verbose_last_epoch,
        )

        # Résumé de l'epoch
        print(
            f"  train_loss={train_loss:.4f} | train_acc={train_acc:.4f}\n"
            f"  val_loss={val_loss:.4f}   | val_acc={val_acc:.4f} | val_f1={val_f1:.4f}"
        )

        # Historique
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)
        history["val_f1"].append(val_f1)
        history["learning_rate"].append(current_lr)

        # Sauvegarde du meilleur modèle
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_model(model, best_model_path)
            print(f"  ✓ Nouveau meilleur modèle sauvegardé (val_loss={best_val_loss:.4f})")

    # ------------------------------------------------------------------
    # 6. Visualisations finales
    # ------------------------------------------------------------------
    plot_learning_curves(history, save_dir=config["figures_dir"])
    plot_confusion_matrix(y_true, y_pred, label_names, save_dir=config["figures_dir"])

    # Sauvegarde de l'historique
    history_path = os.path.join(config["checkpoint_dir"], "history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n[train] Historique sauvegardé → {history_path}")
    print(f"[train] Entraînement terminé. Meilleur val_loss : {best_val_loss:.4f}")


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tuning BERT — Classification de films")
    parser.add_argument("--data_path", type=str, default=CONFIG["data_path"])
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--batch_size", type=int, default=CONFIG["batch_size"])
    parser.add_argument("--lr", type=float, default=CONFIG["learning_rate"])
    parser.add_argument("--max_length", type=int, default=CONFIG["max_length"])
    parser.add_argument("--model_name", type=str, default=CONFIG["model_name"])
    args = parser.parse_args()

    CONFIG.update({
        "data_path": args.data_path,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "max_length": args.max_length,
        "model_name": args.model_name,
    })

    train(CONFIG)
