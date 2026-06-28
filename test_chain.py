# test_chain.py
from src.ingest import run_ingestion
from src.chain import build_rag_chain, build_debug_chain

# Make sure the vector store is ready
run_ingestion("resumes/", force_rebuild=False)

# ── Test 1: Debug — see what gets retrieved ───────────────────────────────────
print("\n── TEST 1: What does the retriever find? ────────────────────")
debug = build_debug_chain()
debug({"job_description": "Python developer with machine learning experience"})

# ── Test 2: Full chain — get the actual ranking ───────────────────────────────
print("\n── TEST 2: Full RAG chain output ────────────────────────────")
chain = build_rag_chain()

job_description = """
We are looking for a Senior Backend Engineer with:
- 3+ years of Python experience
- Experience with REST APIs and microservices
- Familiarity with SQL databases
- Strong communication skills
"""

result = chain.invoke({"job_description": job_description})
print(result)
