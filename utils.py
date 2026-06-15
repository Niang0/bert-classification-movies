"""
utils.py - Utilitaires : seed, métriques, visualisations des courbes
d'apprentissage et de la matrice de confusion.
"""

import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from typing import List, Dict


# ---------------------------------------------------------------------------
# Reproductibilité
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """
    Fixe le seed pour random, numpy et torch (CPU + CUDA) afin d'assurer
    la reproductibilité des expériences.

    Args:
        seed (int): Valeur du seed (défaut : 42).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Déterminisme CUDA (peut légèrement ralentir l'entraînement)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[utils] Seed fixée à {seed}")


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: List[int],
    y_pred: List[int],
    label_names: List[str] = None,
) -> Dict[str, float]:
    """
    Calcule accuracy et F1-score macro depuis les listes de labels vrais/prédits.

    Args:
        y_true (List[int]): Labels réels.
        y_pred (List[int]): Labels prédits.
        label_names (List[str]): Noms des classes pour le rapport (optionnel).

    Returns:
        dict avec 'accuracy' et 'f1_macro'.
    """
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    if label_names:
        report = classification_report(
            y_true, y_pred, target_names=label_names, zero_division=0
        )
        print(report)

    return {"accuracy": acc, "f1_macro": f1}


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------

def plot_learning_curves(history: Dict[str, List[float]], save_dir: str = ".") -> None:
    """
    Trace et sauvegarde les courbes loss et accuracy (train vs validation).

    Args:
        history (dict): Dictionnaire avec les listes 'train_loss', 'val_loss',
                        'train_accuracy', 'val_accuracy' par epoch.
        save_dir (str): Répertoire de sauvegarde des figures.
    """
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Courbes d'apprentissage — BERT Classification", fontsize=14)

    # --- Loss ---
    axes[0].plot(epochs, history["train_loss"], "b-o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], "r-o", label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # --- Accuracy ---
    axes[1].plot(epochs, history["train_accuracy"], "b-o", label="Train Accuracy")
    axes[1].plot(epochs, history["val_accuracy"], "r-o", label="Val Accuracy")
    if "val_f1" in history:
        axes[1].plot(epochs, history["val_f1"], "g--s", label="Val F1 (macro)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Accuracy & F1")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "learning_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[utils] Courbes sauvegardées → {path}")


def plot_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    label_names: List[str],
    save_dir: str = ".",
    normalize: bool = True,
) -> None:
    """
    Trace et sauvegarde la matrice de confusion.

    Args:
        y_true (List[int]): Labels réels.
        y_pred (List[int]): Labels prédits.
        label_names (List[str]): Noms des classes.
        save_dir (str): Répertoire de sauvegarde.
        normalize (bool): Normaliser la matrice (proportions) si True.
    """
    os.makedirs(save_dir, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
        fmt = ".2f"
    else:
        fmt = "d"

    n = len(label_names)
    fig_size = max(12, n * 0.7)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        xticklabels=label_names,
        yticklabels=label_names,
        cmap="Blues",
        ax=ax,
        linewidths=0.5,
    )
    ax.set_xlabel("Prédit", fontsize=12)
    ax.set_ylabel("Réel", fontsize=12)
    ax.set_title("Matrice de confusion (normalisée)" if normalize else "Matrice de confusion", fontsize=13)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[utils] Matrice de confusion sauvegardée → {path}")
