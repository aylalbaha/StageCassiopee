# Détection d’articles similaires (FR/EN) à grande échelle

Objectif
- Trouver des articles similaires dans une base >20k documents bilingues (français/anglais).
- Approche hybride: thématisation (BERTopic) + similarités d’embeddings (LaBSE, BGE-M3).
- Priorité à la robustesse multilingue et à l’échelle (efficacité VRAM/CPU, batching).

Jeux de données
- Articles FR/EN concaténés à partir de plusieurs CSV (nyt.csv, daily.csv, monde.csv, etc...).
- Nettoyage minimal: dropna, cast en str. Déduplication/filtrage courts recommandés pour améliorer les résultats.

Pipeline (aperçu)
- Encodage multilingue via LaBSE, réduction de dimension (UMAP), clustering thématique (HDBSCAN via BERTopic), représentation de topics (MMR).
- Inférence pour labelliser les articles et détecter les outliers.
- Tests de similarité avec BGE-M3
- Sauvegarde des résultats (max données : nb_articles^nb_articles > 400M), l'approche naïve n'est donc pas recommandé

### Pipeline du Projet

```mermaid
flowchart TD
    A[Données CSV FR/EN] --> B[Embeddings LaBSE]
    B --> C[Entrainement du modèle BERTopic]
    C --> D[Utilisation du modèle pour assigner Topics]
    D --> E{2 choix}
    E --> F[Itération sur chaques articles]
    F --> Z[Comparaison avec BGE-M3 de chaque articles avec m̂ topics]
    E --> G[Itération sur chaque articles]
    Z --> Y{{Nombre de résultats ≈ nb_articles^articles_m_topics<br/>Calcul très coûteux}}
    G --> H[Création d'une fenêtre temporelle avec courbe de Gauss]
    H --> I[Comparaison avec BGE-M3 de chaque articles avec m̂ topics si la date est au dessus du seuil imposé]
    I --> V{{Nombre de résultats dépend du seuil, on peut restreindre les résultats les plus importants}}
```

Scripts principaux
- train_bertopic.py
  - Charge et concatène les CSV, encode avec LaBSE, réduit via UMAP, entraîne BERTopic (MMR), visualise et sauvegarde le modèle.
  - Remarque: le script fournit à BERTopic des embeddings déjà réduits (UMAP externe).
- run_bertopic.py
  - Charge un modèle BERTopic sauvegardé + LaBSE, infère topic_id/probabilités sur de nouveaux articles, gère les outliers (-1), exporte en CSV, visualise les topics.
  - Adapter le nom du modèle sauvegardé selon celui produit à l’entraînement.
- no_umap.py
  - Test simple de similarité (cosinus) sur des exemples FR/EN sans réduction UMAP (CLS + L2-norm).
- BAAIbgeM3.py
  - Calcule 3 similarités (dense/sparse/ColBERT) avec BGE-M3 et un score hybride pondéré.

Installation
- Python 3.9+ recommandé. Installer les dépendances:
  - pip install "bertopic[visualization]" umap-learn sentence-transformers transformers torch scikit-learn pandas numpy tqdm matplotlib
  - pip install FlagEmbedding
- GPU (CUDA) conseillé pour LaBSE/BGE-M3. Sinon, adapter les scripts pour CPU (remplacer .to("cuda")/.cuda() par CPU).

Entraînement (BERTopic)
- Préparer/placer les CSV dans le répertoire courant.
- Lancer:
  - python train_bertopic.py
- Sorties:
  - Modèle BERTopic sauvegardé (ex: bertopic_model_multilingual_labse_WEBALL).
  - Visualisation UMAP (fenêtre interactive si disponible).

Inférence et labellisation
- Vérifier la cohérence du nom du modèle dans run_bertopic.py (paramètre de BERTopic.load).
- Lancer:
  - python run_bertopic.py
- Sorties:
  - results.csv avec topic_id et topic_label (outlier si -1).
  - Visualisation interactive des topics.

Test de similarité (sans UMAP)
- Lancer:
  - python no_umap.py
- Affiche des similarités cosinus attendues plus élevées entre textes sémantiquement proches (FR/EN).

Alternative BGE-M3 (hybride)
- Lancer:
  - python BAAIbgeM3.py
- Affiche dense/sparse/colbert et un score hybride pondéré. Ajuster les poids selon la tâche (calibration/validation conseillée).

Résultats et conclusion
- Le pipeline n'a pas permis d’identifier des groupes thématiques cohérents et de retrouver des articles similaires en FR/EN à grande échelle (>20k).
- Points saillants:
  - LaBSE fournit des embeddings multilingues robustes; la normalisation L2 et la métrique cosinus stabilisent la similarité.
  - La gestion des outliers (-1) évite des assignations forcées.
  - UMAP externe + HDBSCAN via BERTopic donnent des clusters compacts mais montrent une grande dissimilarités en multilingues
  - L’approche BGE-M3 (dense/sparse/ColBERT) fonctionne mais demandent un traitement bien trop important pour la taille de notre dataset sans passer par des topics.
- Conclusion: l’objectif de recherche (retrouver des articles similaires FR/EN) est presque atteint avec cette pipeline.


Limites, commentaires et recommandations
- Utiliser un modèle monolingue pourrait permettre de détecter efficacement des similarités.
- Pour le scaling :
  - Batching adapté à la VRAM (LaBSE/BGE-M3).
  - Sauvegardes incrémentales des embeddings si besoin.

Références utiles
- BERTopic: https://maartengr.github.io/BERTopic/
- LaBSE: https://huggingface.co/sentence-transformers/LaBSE
- BGE-M3: https://huggingface.co/BAAI/bge-m3
