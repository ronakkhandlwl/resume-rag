# test_embeddings.py
import os
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from src.ingest import run_ingestion

load_dotenv()


def print_results(query: str, results: list):
    print(f"\n{'='*60}")
    print(f"Query: '{query}'")
    print(f"{'='*60}")
    for i, (doc, score) in enumerate(results):
        # Chroma returns L2 distance — lower = more similar
        # We convert to a 0-1 similarity for readability
        similarity = round(1 / (1 + score), 3)
        print(f"\n  Result {i+1}  |  candidate: {doc.metadata.get('candidate_name')}  "
              f"|  page: {doc.metadata.get('page')}  |  similarity: {similarity}")
        print(f"  {'-'*50}")
        # Print first 300 chars of the chunk
        preview = doc.page_content[:300].replace("\n", " ")
        print(f"  {preview}...")


# ── Step 1: Build (or load) the vector store ─────────────────────────────────
print("Step 1: Building vector store...")
store = run_ingestion("resumes/", force_rebuild=False)


# ── Step 2: Peek inside ChromaDB ─────────────────────────────────────────────
print("\nStep 2: Peeking inside ChromaDB...")
raw = store._collection.get(limit=2, include=["documents", "metadatas", "embeddings"])

print(f"\nFirst stored document (first 200 chars):")
print(f"  {raw['documents'][0][:200]}")
print(f"\nIts metadata:")
print(f"  {raw['metadatas'][0]}")
print(f"\nIts embedding vector (first 10 of 768 numbers):")
print(f"  {raw['embeddings'][0][:10]}")


# ── Step 3: Run similarity searches ──────────────────────────────────────────
print("\nStep 3: Running similarity searches...")

queries = [
    "Python and machine learning experience",
    "team leadership and project management",
    "React and frontend development",
    "data analysis and SQL",
]

for query in queries:
    results = store.similarity_search_with_score(query, k=3)
    print_results(query, results)


# ── Step 4: Understand what the embedding looks like ─────────────────────────
print(f"\n\n{'='*60}")
print("Step 4: What does an embedding actually look like?")
print(f"{'='*60}")

embeddings_model = OllamaEmbeddings(                      # ← changed
        model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )

texts = [
    "Senior Python developer with 5 years experience",
    "Python engineer, backend development",
    "Graphic designer with Photoshop skills",
]

vectors = embeddings_model.embed_documents(texts)

print(f"\nEach text becomes a vector of {len(vectors[0])} numbers.")
print(f"\nFirst 8 numbers of each embedding:")
for text, vec in zip(texts, vectors):
    preview = str([round(x, 4) for x in vec[:8]])
    print(f"\n  '{text[:45]}'")
    print(f"   {preview}")

# Manual cosine similarity between first two vs first and third
def cosine_sim(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    mag_a = sum(x**2 for x in a) ** 0.5
    mag_b = sum(x**2 for x in b) ** 0.5
    return round(dot / (mag_a * mag_b), 4)

sim_12 = cosine_sim(vectors[0], vectors[1])
sim_13 = cosine_sim(vectors[0], vectors[2])

print(f"\nCosine similarity:")
print(f"  'Senior Python dev' vs 'Python engineer'   : {sim_12}  (should be HIGH)")
print(f"  'Senior Python dev' vs 'Graphic designer'  : {sim_13}  (should be LOW)")
