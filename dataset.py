"""
dataset.py - Classe Dataset PyTorch pour la classification de plots de films
par origine/ethnie avec BERT.
"""

import torch
from torch.utils.data import Dataset
import pandas as pd
from transformers import BertTokenizer
from typing import Optional


class MoviePlotDataset(Dataset):
    """
    Dataset PyTorch pour la classification de plots de films Wikipedia.

    Prend en entrée un DataFrame avec les colonnes 'Plot' et 'Origin/Ethnicity',
    tokenize les textes avec le tokenizer BERT et retourne les tenseurs
    nécessaires pour le fine-tuning.

    Args:
        dataframe (pd.DataFrame): DataFrame contenant les colonnes 'Plot' et 'label'.
        tokenizer (BertTokenizer): Tokenizer BERT pré-entraîné.
        max_length (int): Longueur maximale de la séquence tokenisée (défaut : 256).
    """

    def __init__(self, dataframe: pd.DataFrame, tokenizer: BertTokenizer, max_length: int = 256):
        self.texts = dataframe["Plot"].tolist()
        self.labels = dataframe["label"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        """Retourne le nombre d'exemples dans le dataset."""
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        """
        Retourne un exemple tokenisé avec ses masques d'attention et son label.

        Args:
            idx (int): Indice de l'exemple.

        Returns:
            dict avec les clés 'input_ids', 'attention_mask', 'label'.
        """
        text = str(self.texts[idx])
        label = self.labels[idx]

        # Tokenisation avec padding, truncation et masque d'attention
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),       # (max_length,)
            "attention_mask": encoding["attention_mask"].squeeze(0),  # (max_length,)
            "label": torch.tensor(label, dtype=torch.long),
        }
