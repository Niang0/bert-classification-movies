# 🎬 BERT Classification — Movie Plot Origin

**Devoir Pratique n°3 — NLP avec PyTorch**
*Fine-tuning de BERT pour la classification de texte*

---

## 👥 Binôme

| Membre | Rôle principal |
|--------|---------------|
| Abdou Salam NIANG | Préparation des données, DataLoader, entraînement |
| Mouhamed DIOUF | Modèle, métriques, interface Gradio |

---

## 📊 Dataset

**Source :** [Wikipedia Movie Plots](https://www.kaggle.com/datasets/jrobischon/wikipedia-movie-plots)
**Fichier :** `wiki_movie_plots_deduped.csv`

### Statistiques

| Indicateur | Valeur |
|------------|--------|
| Exemples totaux | 34 886 |
| Colonne texte | `Plot` |
| Colonne cible | `Origin/Ethnicity` |
| Classes (brut) | 24 |
| Classes retenues (≥ 50 ex.) | 22 |
| Longueur moyenne (mots) | 372 |
| Longueur médiane (mots) | 284 |
| Longueur max (mots) | 6 752 |

### Distribution des classes

| Origine | Exemples | % |
|---------|----------|---|
| American | 17 377 | 49.8 % |
| British | 3 670 | 10.5 % |
| Bollywood | 2 931 | 8.4 % |
| Tamil | 2 599 | 7.5 % |
| Telugu | 1 311 | 3.8 % |
| Japanese | 1 188 | 3.4 % |
| ... | ... | ... |

**⚠️ Déséquilibre significatif :** la classe American représente ~50 % du dataset.
**Stratégie adoptée :**
- Conserver toutes les classes avec ≥ 50 exemples
- Utiliser le **F1-macro** comme métrique principale (pénalise les classes minoritaires)
- Évaluation via matrice de confusion normalisée pour identifier les classes difficiles

### 5 Exemples

```
[American]    "A bartender is working at a saloon, serving drinks to customers..."
[British]     "A young woman arrives in London seeking her fortune in the city..."
[Bollywood]   "A poor villager falls in love with a rich landlord's daughter..."
[Japanese]    "A masterless samurai arrives in a town divided by rival clans..."
[Tamil]       "A college student fights against a corrupt local politician..."
```

---

## 🤖 Modèle et Choix Techniques

### Modèle de base

**`bert-base-uncased`** — choix justifié par :
- Les plots Wikipedia sont en anglais
- 110M paramètres, adapté à un fine-tuning sur GPU T4 (Colab)
- Performances documentées excellentes sur la classification de texte

### Tête de classification

`BertForSequenceClassification` ajoute automatiquement :
```
[CLS] token embedding → Dropout(0.1) → Linear(768, num_labels)
```
Le token `[CLS]` agrège la représentation globale de la séquence.

### `max_length = 256`

La longueur médiane des plots est 284 tokens, mais 25 % des exemples ont moins de 122 tokens. On choisit 256 pour couvrir ~50 % des cas sans exploser la mémoire. Les textes plus longs sont tronqués (début conservé, où l'essentiel narratif se trouve).

### Hyperparamètres

| Paramètre | Valeur | Justification |
|-----------|--------|---------------|
| `learning_rate` | 3e-5 | Centre de la plage [2e-5, 5e-5] recommandée pour BERT |
| `batch_size` | 16 | Compatible T4 16GB avec max_length=256 |
| `epochs` | 4 | BERT converge rapidement ; au-delà → overfitting |
| `weight_decay` | 0.01 | Régularisation L2 standard via AdamW |
| `warmup_ratio` | 10 % | Stabilise les premières étapes de fine-tuning |
| `max_length` | 256 | Voir justification ci-dessus |
| `seed` | 42 | Reproductibilité complète |

### Optimiseur et Scheduler

- **AdamW** avec `weight_decay=0.01` (évite la décroissance de poids sur les biais)
- **Linear warmup scheduler** : LR monte linéairement sur les 10 % premiers steps, puis descend jusqu'à 0

---

## 🚀 Installation et Exécution

### Prérequis

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou : venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### Données

Placez `wiki_movie_plots_deduped.csv` dans le dossier `data/` :
```
bert-classification-movies/
└── data/
    └── wiki_movie_plots_deduped.csv
```

### Entraînement

```bash
python train.py
```

Options :
```bash
python train.py --epochs 4 --batch_size 16 --lr 3e-5 --max_length 256
```

Le script produit :
- `checkpoints/best_model.pt` — meilleur modèle (val_loss minimum)
- `checkpoints/label_encoder.json` — mapping index → classe
- `checkpoints/history.json` — historique des métriques
- `figures/learning_curves.png`
- `figures/confusion_matrix.png`

### Démo Gradio

```bash
python demo.py
```

Ouvre une interface web sur `http://localhost:7860`

---

## 📈 Résultats

L'entraînement a été mené sur 4 epochs. Les résultats détaillés du meilleur checkpoint (Epoch 2, sur la base du `val_loss`) et de l'état final (Epoch 4) sont présentés ci-dessous :

| Métrique | Meilleur checkpoint (Epoch 2) | État final (Epoch 4) |
|----------|-------------------------------|----------------------|
| **Loss d'entraînement** | 0.4493 | 0.1890 |
| **Loss de validation** | **0.5824** | 0.7378 |
| **Précision (val_accuracy)** | 82.85 % | 84.10 % |
| **F1-score macro (val_f1_macro)** | 71.89 % | 71.84 % |

*Le modèle commence à sur-apprendre (overfitting) légèrement après la deuxième époque, comme le montre la remontée de la `val_loss`. Le meilleur modèle sauvegardé correspond donc à l'époque 2.*

### Courbes d'apprentissage

![Learning Curves](figures/learning_curves.png)

### Matrice de confusion

![Confusion Matrix](figures/confusion_matrix.png)

### Capture d'écran de la démo Gradio

Voici une capture d'écran de la démonstration interactive de Gradio en cours d'utilisation, affichant la classification pour un synopsis de test :

![Démo Gradio](figures/demo_screenshot.png)

---

## 🗂 Structure du Projet

```
bert-classification-movies/
├── data/
│   └── wiki_movie_plots_deduped.csv
├── checkpoints/
│   ├── best_model.pt
│   ├── label_encoder.json
│   └── history.json
├── figures/
│   ├── learning_curves.png
│   └── confusion_matrix.png
├── dataset.py        ← Classe MoviePlotDataset
├── model.py          ← Chargement / sauvegarde BERT
├── train.py          ← Pipeline d'entraînement complet
├── demo.py           ← Interface Gradio
├── utils.py          ← Seed, métriques, visualisations
├── requirements.txt
└── README.md
```

---

## ⚠️ Points de Vigilance

- **Masque d'attention** : toujours passé au modèle (`attention_mask=attention_mask`)
- **Mode éval** : `model.eval()` + `torch.no_grad()` pendant la validation
- **Labels entiers** : `CrossEntropyLoss` attend des `torch.long`, pas des one-hot
- **Seed fixée** pour la reproductibilité (`random`, `numpy`, `torch`, `cuda`)
- **`.gitignore`** : `data/*.csv`, `checkpoints/*.pt` non poussés sur GitHub
