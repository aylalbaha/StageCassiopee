from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np

##### test_embedding_model.py #####
# Ce programme permet de tester les modèles d'embeddings
# Il permet donc de choisir le modèle qui donne la plus grande similarité pour des textes multilingues.
# Il utilise la bibliothèque Hugging Face Transformers.

# Load model
model_name = "Alibaba-NLP/gte-Qwen2-1.5B-instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
model.eval().cuda()  # Remove `.cuda()` if using CPU

sentences = [
    "The president gave a speech about climate change.",
    "Le président a fait un discours sur le changement climatique."
]

# Tokenize + forward
inputs = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt").to("cuda")

with torch.no_grad():
    outputs = model(**inputs)
    embeddings = outputs.last_hidden_state[:, 0]  # CLS token
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    embeddings = embeddings.cpu().numpy()

# Cosine similarity
cos_sim = np.dot(embeddings[0], embeddings[1])
print(f"🔍 Cosine similarity between EN/FR (Qwen2): {cos_sim:.3f}")
