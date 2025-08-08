import pandas as pd
from bertopic import BERTopic
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
import torch

##### run_bertopic.py #####
# Ce programme permet de tester le modèle entrainé dans train_bertopic.py
# Il faut pour pouvoir le faire fonctionner de récupérer la classe de Wrapper de notre modèle d'embedding (ici toujours LaBSE)
# Il va ensuite assigner les topics aux articles qu'on lui donne et en sortir le résultats
# On obtient également une visualisation des topics en 2D, qu'on peut utiliser pour explorer les relations entre les articles.
# Dans le cas idéal, on aimerait voir les topics français et anglais rassemblé par le sens


class LaBSEEmbeddingWrapper:
    # Wrapper LaBSE pour produire des embeddings de phrases multilingues (FR/EN).
    def __init__(self, model_name="sentence-transformers/LaBSE", device=None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")  # Utilise le GPU si dispo
        self.model.to(self.device)
        self.model.eval()  # Mode évaluation (désactive dropout, etc.)

    def encode(self, texts, batch_size=16, **kwargs):
        # Encodage par lots pour limiter l'usage mémoire et accélérer sur GPU.
        embeddings = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                batch = [f"{text}" for text in batch]
                # Tokenisation avec padding/truncation; 512 est la longueur standard (514 sera tronqué selon la config du modèle).
                inputs = self.tokenizer(batch, padding=True, truncation=True, max_length=514, return_tensors="pt").to(self.device)
                outputs = self.model(**inputs)
                # Représentation via le token [CLS]; alternative possible: mean pooling (non modifiée ici).
                cls_embeddings = outputs.last_hidden_state[:, 0]
                # Normalisation L2 pour stabiliser les distances cosinus et le clustering
                cls_embeddings = torch.nn.functional.normalize(cls_embeddings, p=2, dim=1)
                embeddings.append(cls_embeddings.cpu())
        return torch.cat(embeddings).numpy()

# Chargement des données à labelliser (ici un csv contenant 3 textes similaires ou non en plusieurs langues)
df = pd.read_csv("mix_topics_test.csv")

# Préparation des articles; ici on limite à 1000 pour accélérer (adapter selon besoins).
articles = df["content"].dropna().astype(str)[:1000]
df_filtered = df.loc[articles.index].copy()

# Initialisation de l'encodeur LaBSE (sera utilisé par BERTopic pour l'inférence)
embedding_model = LaBSEEmbeddingWrapper()

# Chargement du modèle BERTopic entraîné.
# NOTE: Vérifier que le nom correspond bien à celui sauvegardé (ex: "bertopic_model_multilingual_labse_WEBALL" si issu du script d'entraînement).
model = BERTopic.load("bertopic_model_multilingual_labse", embedding_model=embedding_model)

# Boucle de labellisation article par article.
# NOTE: Pour accélérer, on peut vectoriser en passant une liste complète à model.transform(docs) au lieu d'une boucle.
topic_ids = []
labels = []
for article in tqdm(articles, desc="Labelling articles"):
    topics, probs = model.transform([article])
    # Gestion des outliers: si le topic le plus probable est -1, on tente le suivant si présent
    if topics[0] == -1 and len(topics) > 1:
        topic = topics[1]
        if topic == -1:
            labels.append("outlier")
            topic_ids.append(-1)
        else:
            # get_topic renvoie [(mot, poids), ...]; on construit un label simple en joignant les mots.
            topic_name = model.get_topic(topic)
            label = ", ".join([word for word, _ in topic_name])
            labels.append(label)
            topic_ids.append(topic)
    elif topics[0] == -1:
        labels.append("outlier")
        topic_ids.append(-1)
    else:
        topic_name = model.get_topic(topics[0])
        # Astuce: on peut limiter le nombre de mots (ex: [:5]) pour des labels plus courts.
        label = ", ".join([word for word, _ in topic_name])
        labels.append(label)
        topic_ids.append(topics[0])

# Sauvegarde des résultats (topics et labels) pour analyse ultérieure
df_filtered["topic_label"] = labels
df_filtered["topic_id"] = topic_ids
df_filtered.to_csv("results.csv", index=False)

# Visualisation des topics (interactive)
fig = model.visualize_topics()
# NOTE: En environnement sans affichage (serveur), utiliser fig.write_html("topics.html") ou plt.savefig(...) plutôt que show().
fig.show()

print("Articles labeled and saved")