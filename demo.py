import json
import torch
import torch.nn.functional as F
import gradio as gr
from transformers import BertTokenizer
from model import load_saved_model

# Configuration du device et des classes
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 22

# Chargement du modèle et du tokenizer
model_path = "checkpoints/best_model.pt"
model = load_saved_model(model_path, num_labels=num_classes, device=device)
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

# Chargement du dictionnaire des classes
with open("checkpoints/label_encoder.json", "r", encoding="utf-8") as f:
    classes = json.load(f)

def predict(text):
    if not text.strip():
        return {}
    
    # Tokenisation du texte d'entrée
    inputs = tokenizer(
        text,
        max_length=256,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )
    
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    
    # Inférence sans calcul de gradient
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1).squeeze(0)
    
    # Association des classes et probabilités
    probs_dict = {classes[i]: float(probs[i]) for i in range(len(classes))}
    
    # Tri et sélection du top 5 pour l'affichage
    sorted_probs = sorted(probs_dict.items(), key=lambda x: x[1], reverse=True)[:5]
    top_predictions = {k: v for k, v in sorted_probs}
    
    return top_predictions

# Design de l'interface web
theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="slate",
    neutral_hue="slate"
)

with gr.Blocks(theme=theme, title="BERT Movie Plot Origin Classifier") as demo:
    gr.Markdown(
        """
        # 🎬 Classification d'Origine de Films avec BERT
        
        Cette application utilise un modèle **BERT (bert-base-uncased)** fine-tuné en PyTorch.
        Saisissez le synopsis (*Plot*) d'un film en anglais pour prédire son origine culturelle ou son ethnie.
        """
    )
    
    with gr.Row():
        with gr.Column(scale=3):
            input_text = gr.Textbox(
                label="Synopsis du film (en anglais)",
                placeholder="Entrez le synopsis ici...",
                lines=8,
                max_lines=15
            )
            submit_btn = gr.Button("Analyser le synopsis", variant="primary")
            
        with gr.Column(scale=2):
            output_label = gr.Label(
                label="Résultats (Top 5)",
                num_top_classes=5
            )
            
    submit_btn.click(
        fn=predict,
        inputs=input_text,
        outputs=output_label
    )
    
    gr.Examples(
        examples=[
            [
                "In the year 2045, a retired cyborg soldier is pulled back into action when an rogue artificial intelligence takes control of the city's power grid. Along with a young rebel hacker, he must infiltrate the high-security server tower to upload a shutdown virus before the city is permanently destroyed."
            ],
            [
                "A poor singer from a small village travels to Mumbai to pursue his dreams. There, he falls deeply in love with the daughter of a wealthy music mogul. However, her family opposes their union, forcing the young lovers to fight against societal expectations and family pressure amid musical blockbusters."
            ],
            [
                "Set in late 19th-century England, a young governess arrives at a remote estate in Yorkshire to care for a wealthy landlord's niece. She soon uncovers dark secrets about the family's past and the mysterious disappearance of her predecessor, all while navigating the strict social classes of the Victorian era."
            ]
        ],
        inputs=input_text,
        label="Exemples de synopsis"
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
