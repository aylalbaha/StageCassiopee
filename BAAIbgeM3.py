from FlagEmbedding import BGEM3FlagModel
import numpy as np

# Modèle BGE-M3 (multilingue) fournissant 3 signaux complémentaires:
# - dense (sémantique), - sparse (lexical appris type SPLADE), - colbert (multi-vecteurs passage/late interaction).
# Note: use_fp16=True recommandé sur GPU compatible pour vitesse/mémoire; garder False si CPU.
model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=False)

# Exemple: deux paraphrases proches (même sujet/terminologie) pour illustrer la cohérence sémantique vs lexicale.
article1 = "Le gouvernement a publié un rapport sur la réforme du travail."
article2 = "Un document officiel du gouvernement détaille les changements de la politique du travail."

# similarity() calcule les 3 scores:
# - return_dense: similarité d'embeddings denses (sémantique).
# - return_sparse: similarité lexicalement informée (apprise), robuste aux termes clés.
# - return_colbert: matching fin multi-vecteurs (sensibilité aux termes alignés).
# Les entrées sont des listes (peuvent être batchées).
res = model.similarity(
    [article1],
    [article2],
    return_dense=True,
    return_sparse=True,
    return_colbert=True
)

# Interprétation: valeurs plus élevées = plus similaire. Les échelles peuvent différer entre têtes (ne pas supposer comparabilité directe sans calibration).
dense_score = res['dense'][0, 0].item()     # Sémantique globale
sparse_score = res['sparse'][0, 0].item()   # Lexical appris (favorise mots pertinents)
colbert_score = res['colbert'][0, 0].item() # Interaction fine terme-terme

print("Scores de similarité entre article1 et article2 :")
print(f"• Dense (sémantique)        : {dense_score:.4f}")
print(f"• Sparse (lexical learned) : {sparse_score:.4f}")
print(f"• Multi-vecteurs (ColBERT): {colbert_score:.4f}")

# Pondération hybride simple (heuristique). À ajuster selon tâche/données:
# - Normaliser/standardiser les scores peut être nécessaire si les plages diffèrent.
# - On peut apprendre ces poids via validation ou régression/logistic si labels disponibles.
hybrid_score = dense_score * 0.5 + sparse_score * 0.3 + colbert_score * 0.2
print(f"• Score hybride pondéré     : {hybrid_score:.4f}")
