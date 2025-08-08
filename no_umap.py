from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np

##### no_umap.py #####
# Programme simple permettant de tester les similarités entre articles selon un modèle d'embedding
# Ce programme diffère de test_embedding_model.py car il n'utilise pas UMAP pour la réduction de dimensionnalité.
# Il sert de test pour voir les différences de micro changements dans le fonctionnement de BERTopic pour obtenir les meilleurs résultats
# On utilise des textes en français et en anglais ainsi que des textes raccourcis qui devraient garder le même sens mais utilisent moins de mots.
# Ceci est dû à la méthode de TF-IDF utilisé par BERTopic qui permet de conserver les mots les plus significatifs tout en réduisant la dimensionnalité.
# NOTE: Ce script suppose qu'un GPU CUDA est disponible (model.eval().cuda()). Sur CPU, cela plantera; adapter en conséquence si besoin.

MODEL_NAME = "sentence-transformers/LaBSE"  # Modèle multilingue (FR/EN) de grande taille; premier téléchargement mis en cache (~HF_HOME).

# Chargement du tokenizer et du modèle; ici on force sur GPU via .cuda()
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# Chargement modèle sur GPU et passage en mode évaluation: pas de gradients, moins de mémoire, calcul plus rapide.
# Astuce: si pas de GPU, remplacer .to("cuda") par .to("cpu") partout (ou retirer .cuda()).
model = AutoModel.from_pretrained(MODEL_NAME).eval().cuda()

def encode(texts):
    # Encodage batched; pour de gros lots, ajuster la taille du batch selon la VRAM dispo.
    # max_length=514: la plupart des modèles tronquent à 512; le tokenizer gère la coupure automatiquement.
    texts = [f"{t.strip()}" for t in texts]
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=514, return_tensors="pt").to("cuda")
    with torch.no_grad():  # Désactive l'autograd pendant l'inférence (gain mémoire/temps).
        outputs = model(**tokens)
        # Représentation via [CLS]; alternative: mean pooling (souvent plus stable) — non modifiée ici.
        # Normalisation L2: rend le produit scalaire équivalent à la similarité cosinus.
        embs = torch.nn.functional.normalize(outputs.last_hidden_state[:, 0], p=2, dim=1)
    return embs.cpu().numpy()

# Exemples FR/EN + un résumé + un texte sans rapport pour observer les écarts de similarité.
# Remarque: les textes courts vs longs permettent d'évaluer la robustesse sémantique de l'embedding.
fr = """Le Programme alimentaire mondial des Nations unies (PAM) affirme que la crise alimentaire à Gaza a atteint « des niveaux de désespoir inédits et stupéfiants ». Ross Smith, directeur de la préparation et de la réponse aux urgences au sein du PAM, a déclaré aux journalistes, lundi, que près de 100 000 femmes et enfants souffraient de malnutrition aiguë sévère, et qu’un tiers de la population de Gaza était privée de nourriture depuis plusieurs jours."""

nyt_full = """More than 100 aid agencies and rights groups, including Save the Children and Doctors Without Borders, warned on Wednesday that “mass starvation” was spreading across Gaza, adding to growing calls for Israel to lift restrictions on humanitarian aid to the besieged enclave."""

nyt_summary = """In the midst of the ongoing Palestine-Israel war, Gaza City faces a devastating famine as thousands of families struggle to survive without adequate food, clean water, or medical supplies, with humanitarian organizations warning that the blockade and continuous conflict have led to unprecedented levels of malnutrition, hunger, and suffering."""

unrelated = """The Federal Reserve raised interest rates again today as inflation continues to pressure global markets, sending shockwaves through financial institutions and stock exchanges worldwide."""

# Attendu: FR ~ NYT (full/summary) > Unrelated; NYT full ~ NYT summary élevé; scores proches de 1 = très similaires.
embs = encode([fr, nyt_full, nyt_summary, unrelated])

# Produit scalaire = cosinus ici grâce à la normalisation L2 précédente
cos = lambda a, b: float(np.dot(a, b))

# Affichage arrondi à 3 décimales pour lecture rapide
# Interprétation: proche de 1 = très similaire; proche de 0 = peu similaire; négatif = dissemblable.
print(f"FR ↔ NYT full:     {cos(embs[0], embs[1]):.3f}")
print(f"FR ↔ NYT summary:  {cos(embs[0], embs[2]):.3f}")
print(f"NYT full ↔ summary:{cos(embs[1], embs[2]):.3f}")
print(f"FR ↔ Unrelated:    {cos(embs[0], embs[3]):.3f}")
print(f"NYT full ↔ Unrelated: {cos(embs[1], embs[3]):.3f}")
print(f"NYT summary ↔ Unrelated: {cos(embs[2], embs[3]):.3f}")
