"""
model.py - Chargement du modèle BERT pré-entraîné pour la classification
de texte (plots de films → origine/ethnie).
"""

import torch
import torch.nn as nn
from transformers import BertForSequenceClassification, BertTokenizer
from typing import Tuple


def load_model_and_tokenizer(
    num_labels: int,
    model_name: str = "bert-base-uncased",
    device: torch.device = None,
) -> Tuple[BertForSequenceClassification, BertTokenizer]:
    """
    Charge le modèle BERT pré-entraîné avec une tête de classification linéaire
    et le tokenizer associé depuis Hugging Face Hub.

    La tête de classification ajoutée par BertForSequenceClassification est :
        Dropout → Linear(hidden_size=768, num_labels)

    Args:
        num_labels (int): Nombre de classes (origines/ethnies).
        model_name (str): Identifiant du modèle sur Hugging Face Hub.
        device (torch.device): Dispositif cible (cpu / cuda). Inféré si None.

    Returns:
        Tuple (model, tokenizer) prêts à l'emploi.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[model] Chargement de '{model_name}' avec {num_labels} classes...")

    tokenizer = BertTokenizer.from_pretrained(model_name)

    model = BertForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        # Ignorer les poids de la tête de classification (initialisée aléatoirement)
        ignore_mismatched_sizes=True,
    )

    model = model.to(device)
    print(f"[model] Modèle chargé sur {device} — {count_parameters(model):,} paramètres entraînables.")

    return model, tokenizer


def count_parameters(model: nn.Module) -> int:
    """
    Compte le nombre total de paramètres entraînables du modèle.

    Args:
        model (nn.Module): Modèle PyTorch.

    Returns:
        int: Nombre de paramètres entraînables.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_model(model: BertForSequenceClassification, path: str) -> None:
    """
    Sauvegarde uniquement le state_dict du modèle (checkpoint léger).

    Args:
        model (BertForSequenceClassification): Modèle à sauvegarder.
        path (str): Chemin du fichier de sortie (.pt).
    """
    torch.save(model.state_dict(), path)
    print(f"[model] Modèle sauvegardé → {path}")


def load_saved_model(
    path: str,
    num_labels: int,
    model_name: str = "bert-base-uncased",
    device: torch.device = None,
) -> BertForSequenceClassification:
    """
    Recharge un modèle depuis un checkpoint sauvegardé.

    Args:
        path (str): Chemin vers le fichier .pt.
        num_labels (int): Nombre de classes.
        model_name (str): Identifiant du modèle de base.
        device (torch.device): Dispositif cible.

    Returns:
        BertForSequenceClassification avec les poids chargés, en mode eval.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, _ = load_model_and_tokenizer(num_labels, model_name, device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    print(f"[model] Checkpoint chargé depuis {path}")
    return model
