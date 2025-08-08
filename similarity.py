import os
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.nn.functional import softmax
from tqdm import tqdm

##### similarity.py #####
# Premier jet de test de similarités avec topics distincts
# Nous dressons une liste de topics et nous essayons avec un zero-shot classifier de déterminer les topics de chaque article.
# Ensuite pour chaque articles de même topic dans une fenêtre temporelle donnée, nous calculons la similarité entre les embeddings.


# Optional: Enable expandable memory handling
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Load model & tokenizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-mnli")
model = AutoModelForSequenceClassification.from_pretrained("facebook/bart-large-mnli").to(device)
model.eval()

# Define topics
labels = [
    "US elections", "climate change", "space exploration", "pandemics", "racial justice",
    "immigration", "terrorism", "middle east politics", "AI and technology",
    "big tech regulation", "global economy", "Ukraine conflict", "European Union",
    "surveillance", "gender equality", "stock market", "education reform", "gun violence",
    "public health", "China", "Russia", "NATO", "freedom of speech", "media bias",
    "social media", "cybersecurity", "police violence", "diplomacy", "energy crisis",
    "fossil fuels", "renewable energy", "healthcare", "mental health", "voting rights",
    "labor rights", "minimum wage", "universal basic income", "housing crisis",
    "affordable housing", "public transportation", "urban development", "rural issues",
    "agriculture", "food security", "water scarcity", "biodiversity", "deforestation",
    "ocean pollution", "air quality", "waste management", "recycling", "sustainable development",
    "indigenous rights", "LGBTQ+ rights", "privacy", "data protection", "blockchain",
    "cryptocurrency", "financial regulation", "interest rates", "inflation", "trade wars",
    "supply chain", "automation", "robotics", "quantum computing", "internet censorship",
    "fake news", "disinformation", "vaccines", "infectious diseases", "opioid crisis",
    "drug policy", "marijuana legalization", "prison reform", "criminal justice",
    "police reform", "gun control", "school shootings", "student debt", "tuition fees",
    "teacher strikes", "standardized testing", "remote learning", "childcare", "family leave",
    "paid parental leave", "workplace discrimination", "sexual harassment", "MeToo movement",
    "transgender rights", "same-sex marriage", "hate crimes", "antisemitism", "islamophobia",
    "refugee crisis", "border security", "asylum policy", "human trafficking", "child labor",
    "modern slavery", "corporate tax", "tax evasion", "offshore banking", "wealth inequality",
    "poverty", "homelessness", "food deserts", "nutrition", "obesity", "diabetes",
    "cancer research", "rare diseases", "health insurance", "medicare", "medicaid",
    "pharmaceutical industry", "drug pricing", "clinical trials", "stem cell research",
    "genetic engineering", "CRISPR", "bioethics", "animal rights", "factory farming",
    "organic farming", "pesticides", "GMOs", "climate policy", "carbon emissions",
    "carbon tax", "cap and trade", "green new deal", "environmental justice",
    "natural disasters", "wildfires", "hurricanes", "earthquakes", "disaster relief",
    "humanitarian aid", "international development", "foreign aid", "peacekeeping",
    "arms control", "nuclear weapons", "military spending", "defense policy", "veterans affairs",
]

# Load & filter articles
df = pd.read_csv("article_daily_cleaned.csv")
df['date'] = pd.to_datetime(df['date'])
df = df[df['date'].dt.year == 2015]

# Sample 30 per month
sampled_df = (
    df.groupby(df['date'].dt.to_period('M'))
      .apply(lambda x: x.sample(n=min(30, len(x)), random_state=42))
      .reset_index(drop=True)
)

# Optional: Truncate text (reduces token count)
sampled_df["short_text"] = sampled_df["content"].astype(str).str.slice(0, 1000)

# Batch zero-shot classifier
def batch_zero_shot(texts, labels, batch_size=1):
    scores = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Classifying"):
        batch_texts = texts[i:i+batch_size]
        all_pairs = []
        for text in batch_texts:
            all_pairs.extend([f"{text} </s> This text is about {label}" for label in labels])

        try:
            inputs = tokenizer(all_pairs, return_tensors='pt', padding=True, truncation=True).to(device)
            with torch.no_grad():
                logits = model(**inputs).logits[:, [0, 2]]  # contradiction vs entailment
                entailment = softmax(logits, dim=1)[:, 1]
            entailment = entailment.view(len(batch_texts), len(labels))
            scores.append(entailment.cpu())

        except torch.cuda.OutOfMemoryError:
            print(f"⚠️ Out of memory at index {i}. Reducing batch size or text length may help.")
            torch.cuda.empty_cache()
            continue

        # Free memory
        del inputs, logits, entailment
        torch.cuda.empty_cache()

    return torch.cat(scores, dim=0) if scores else torch.zeros((len(texts), len(labels)))

# Run classifier
result = batch_zero_shot(sampled_df['short_text'].tolist(), labels, batch_size=1).numpy()

# Add top topic to DataFrame
sampled_df['predicted_topic'] = [labels[i] for i in torch.argmax(torch.tensor(result), dim=1)]

# Print example results
for i, row in sampled_df.iterrows():
    print(f"\n📰 {row['title'][:100]}")
    for j, label in enumerate(labels):
        print(f"  {label:25}: {result[i][j]:.4f}")
