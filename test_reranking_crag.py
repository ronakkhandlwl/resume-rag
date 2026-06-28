# test_reranking_crag.py
from src.ingest import run_ingestion
from src.retriever import get_retriever
from src.reranker import rerank, rerank_with_explanation
from src.chain import build_rag_chain, build_advanced_chain

run_ingestion("resumes/", force_rebuild=False)
retriever = get_retriever(k=8)

JOB_DESCRIPTION = """
Senior Data Engineer with experience in:
- Building ETL pipelines and data warehouses
- Python and SQL at an advanced level
- Cloud data platforms (Snowflake, BigQuery, or Redshift)
- Orchestration tools like Airflow or Prefect
"""

# ── Test 1: See reranking change the order ────────────────────────────────────
print("="*60)
print("TEST 1: Reranking — before vs after")
print("="*60)

docs = retriever.invoke(JOB_DESCRIPTION)
print(f"\nBefore reranking (vector order):")
for i, doc in enumerate(docs[:6], 1):
    print(f"  #{i} {doc.metadata.get('candidate_name'):<25} "
          f"{doc.page_content[:60].replace(chr(10),' ')}...")

print(f"\nAfter reranking (cross-encoder order):")
reranked = rerank_with_explanation(JOB_DESCRIPTION, docs, top_n=6)


# ── Test 2: Good match — real candidates ─────────────────────────────────────
print("\n\n" + "="*60)
print("TEST 2: Full advanced chain — real job description")
print("="*60)

chain = build_advanced_chain(use_multi_query=True)
result = chain.invoke({"job_description": JOB_DESCRIPTION})
print(result)


# ── Test 3: BAD match — role your resumes can't fill ─────────────────────────
print("\n\n" + "="*60)
print("TEST 3: CRAG catches a bad match")
print("="*60)

impossible_jd = """
We need a neurosurgeon with 15 years of operating room experience,
board certification in neurosurgery, and expertise in robotic
spine surgery using the Mazor X system.
"""

result_bad = chain.invoke({"job_description": impossible_jd})
print(result_bad)


# ── Test 4: Side-by-side — Phase 4 chain vs advanced chain ───────────────────
print("\n\n" + "="*60)
print("TEST 4: Phase 4 basic chain vs Phase 6 advanced chain")
print("="*60)

basic_chain    = build_rag_chain()
advanced_chain = build_advanced_chain(use_multi_query=False)

print("\n── Basic chain (Phase 4) ──")
basic_result = basic_chain.invoke({"job_description": JOB_DESCRIPTION})
print(basic_result[:500])

print("\n── Advanced chain (Phase 6) ──")
advanced_result = advanced_chain.invoke({"job_description": JOB_DESCRIPTION})
print(advanced_result[:500])

print("\n\nCompare the Rank 1 candidates and match scores between the two.")