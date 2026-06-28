# test_chunking.py
from src.ingest import load_resumes, chunk_recursive, chunk_semantic, inspect_chunks

# Step 1: Load your PDFs
docs = load_resumes("resumes/")

if not docs:
    print("No PDFs found in resumes/ folder!")
    print("Add at least one PDF resume to the resumes/ folder and try again.")
    exit()

# Step 2: Try recursive splitting with different chunk sizes
print("\n\n── EXPERIMENT 1: Small chunks (400 chars) ──")
small_chunks = chunk_recursive(docs, chunk_size=400, chunk_overlap=80)
inspect_chunks(small_chunks, n=2)

print("\n\n── EXPERIMENT 2: Medium chunks (800 chars) ──")
medium_chunks = chunk_recursive(docs, chunk_size=800, chunk_overlap=150)
inspect_chunks(medium_chunks, n=2)

print("\n\n── EXPERIMENT 3: Large chunks (1500 chars) ──")
large_chunks = chunk_recursive(docs, chunk_size=1500, chunk_overlap=200)
inspect_chunks(large_chunks, n=2)

# Step 3: Try semantic splitting (makes API calls — uses your quota)
print("\n\n── EXPERIMENT 4: Semantic splitting ──")
print("(This calls the Gemini embeddings API — may take 10-20 seconds)")
semantic_chunks = chunk_semantic(docs)
inspect_chunks(semantic_chunks, n=3)

# Step 4: Summary comparison
print("\n\n── SUMMARY ──")
print(f"Small chunks  (400):  {len(small_chunks):>4} chunks, avg {sum(len(c.page_content) for c in small_chunks)//len(small_chunks)} chars each")
print(f"Medium chunks (800):  {len(medium_chunks):>4} chunks, avg {sum(len(c.page_content) for c in medium_chunks)//len(medium_chunks)} chars each")
print(f"Large chunks (1500):  {len(large_chunks):>4} chunks, avg {sum(len(c.page_content) for c in large_chunks)//len(large_chunks)} chars each")
print(f"Semantic chunks:      {len(semantic_chunks):>4} chunks, avg {sum(len(c.page_content) for c in semantic_chunks)//len(semantic_chunks)} chars each")
