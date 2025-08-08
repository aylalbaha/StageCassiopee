import pandas as pd
from bertopic.representation import KeyBERTInspired
from bertopic import BERTopic
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from bertopic.representation import MaximalMarginalRelevance

from transformers import AutoTokenizer, AutoModel
import torch
from bertopic import BERTopic
from sklearn.metrics.pairwise import cosine_distances
from umap import UMAP

##### train_bertopic.py #####
# Ce programme permet d'entrainer un modèle bertopic
# Bertopic est composé de plusieurs étapes, y compris l'encodage des textes, la réduction de dimensionnalité et le clustering notamment.
# On peut ici modifier le modèle d'embeddings utilisé, par exemple en utilisant LaBSE, qui fonctionne très bien en Français-Anglais.
# Pour pouvoir obtenir des meilleurs résultats multilingues, il faut également modifier le modèle de clustering, comme HDBSCAN.
# Mais également modifier le modèle de réduction de dimensionnalité, comme UMAP.
# Des tests et des modifications seront nécessaires pour affiner ces modèles. Malheureusement, pas de modèle convenable à été trouvé.

# Pipeline: (1) Chargement/fusion des jeux de données -> (2) Embeddings LaBSE (multilingue) -> (3) Réduction de dimension (UMAP)
# -> (4) Clustering/Topics via BERTopic -> (5) Visualisation -> (6) Sauvegarde du modèle.
# Remarque: pour de meilleurs résultats multilingues, ajuster l'encodeur, UMAP et le clusterer (HDBSCAN) selon le corpus.

class LaBSEEmbeddingWrapper:
    # Wrapper simple autour de LaBSE pour produire des embeddings de phrases multilingues (FR/EN).
    def __init__(self, model_name="sentence-transformers/LaBSE", device=None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)  # Tokenizer LaBSE
        self.model = AutoModel.from_pretrained(model_name)          # Modèle LaBSE
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")  # Utilise le GPU si disponible
        self.model.to(self.device)
        self.model.eval()  # Mode évaluation (désactive dropout, etc.)

    def encode(self, texts, batch_size=16, **kwargs):
        # Encodage par lots pour limiter l'usage mémoire et accélérer sur GPU.
        embeddings = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                batch = [f"{text}" for text in batch] 
                # Tokenisation avec padding/truncation à 512 tokens (standard pour les modèles transformers)
                inputs = self.tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
                outputs = self.model(**inputs)
                # Utilisation du vecteur [CLS] comme représentation de phrase (option simple et efficace pour LaBSE)
                cls_embeddings = outputs.last_hidden_state[:, 0]
                # Normalisation L2 pour stabiliser les distances cosinus et le clustering
                cls_embeddings = torch.nn.functional.normalize(cls_embeddings, p=2, dim=1)
                embeddings.append(cls_embeddings.cpu())
        # Retour sous forme de numpy array pour compatibilité large
        return torch.cat(embeddings).numpy()

# Chargement/concaténation des jeux de données (adapter les chemins selon le contexte).
df = pd.read_csv("nyt_with_bias_mini.csv")
df2 = pd.read_csv("daily_with_bias_full_mini.csv")
df3 = pd.read_csv("monde_with_bias_partial_mini.csv")
df = pd.concat([df, df2, df3], ignore_index=True)

# Extraction des contenus texte; suppression des NaN et cast en str.
articles = df["content"].dropna().astype(str)

# Création de la liste de documents avec barre de progression pour suivi.
docs = list(tqdm(articles, desc="Processing articles", total=len(articles)))

# Modèle de représentation MMR: favorise la diversité des mots-clés tout en conservant la pertinence.
representation_model = MaximalMarginalRelevance(diversity=0.3)

# Initialisation de l'encodeur LaBSE (multilingue).
embedding_model = LaBSEEmbeddingWrapper()
# Note: normalize_embeddings=True est ignoré par encode (accepté via **kwargs), la normalisation est déjà faite ligne plus haut.
embeddings = embedding_model.encode(docs, batch_size=32,normalize_embeddings=True)

# Configuration d'UMAP pour réduire la dimension avant clustering.
# - metric="cosine": adapté aux embeddings normalisés
# - n_neighbors: contrôle la granularité locale (plus grand = plus lisse)
# - min_dist: 0.0 pour compacter les clusters
# - n_components: dimension projetée (ici 5D; on visualise plus bas les 2 premières)
umap_model = UMAP(
    metric="cosine",
    n_neighbors=50,
    min_dist=0.0,
    n_components=5,
    verbose=True
)
# Projection UMAP des embeddings (ces vecteurs projetés seront fournis à BERTopic).
umap_projection= umap_model.fit_transform(embeddings)

# Configuration de BERTopic.
# On met embedding_model=None et umap_model=None car on fournit déjà des embeddings projetés (umap_projection).
# representation_model=MMR pour des topics plus diversifiés.
model = BERTopic(
    embedding_model=None,
    umap_model=None,
    representation_model=MaximalMarginalRelevance(),
    hdbscan_model=None,  # Laisser par défaut; ajuster HDBSCAN au besoin (min_cluster_size, min_samples...)
    verbose=True
)

import matplotlib.pyplot as plt

# Visualisation rapide des 2 premières dimensions UMAP (aperçu des structures de clusters)
plt.figure(figsize=(12, 8))
plt.scatter(umap_projection[:, 0], umap_projection[:, 1], alpha=0.4)
plt.title("UMAP projection of LaBSE embeddings (cosine distance)")
plt.show()

# Entraînement BERTopic: on passe les embeddings projetés (umap_projection) directement.
topics, probs = model.fit_transform(docs,embeddings=umap_projection)

# Sauvegarde du modèle pour réutilisation ultérieure.
model.save("bertopic_model_multilingual_labse_WEBALL")