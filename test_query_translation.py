# test_query_translation.py
from src.ingest import run_ingestion
from src.retriever import get_retriever
from src.query_translation import (
    multi_query_retriever,
    hyde_retriever,
    step_back_retriever,
)
from src.chain import build_translated_chain

# ── Setup ─────────────────────────────────────────────────────────────────────
run_ingestion("resumes/", force_rebuild=False)
retriever = get_retriever(k=5)

JOB_DESCRIPTION = """
We are hiring an entry level engineer to join our tech team. They should have experience building backend systems.
"""


def show_retrieved_candidates(docs: list, label: str):
    """Shows which candidates were retrieved and a preview of why."""
    from collections import Counter
    names = [d.metadata.get("candidate_name", "Unknown") for d in docs]
    counts = Counter(names)
    print(f"\n  Candidates retrieved ({len(docs)} chunks):")
    for name, count in counts.most_common():
        print(f"    {name}: {count} chunk(s)")


# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  EXPERIMENT: Same job description, 4 retrieval strategies")
print("="*65)

# ── Baseline ──────────────────────────────────────────────────────────────────
print("\n\n── BASELINE: Single vector search ──────────────────────────────")
baseline_docs = retriever.invoke(JOB_DESCRIPTION)
show_retrieved_candidates(baseline_docs, "baseline")

# ── Multi-query ───────────────────────────────────────────────────────────────
print("\n\n── MULTI-QUERY ──────────────────────────────────────────────────")
mq_docs = multi_query_retriever(JOB_DESCRIPTION, retriever, n_queries=4)
show_retrieved_candidates(mq_docs, "multi_query")

# ── HyDE ──────────────────────────────────────────────────────────────────────
print("\n\n── HyDE ─────────────────────────────────────────────────────────")
hyde_docs = hyde_retriever(JOB_DESCRIPTION, retriever)
show_retrieved_candidates(hyde_docs, "hyde")

# ── Step-back ─────────────────────────────────────────────────────────────────
print("\n\n── STEP-BACK ────────────────────────────────────────────────────")
sb_docs = step_back_retriever(JOB_DESCRIPTION, retriever)
show_retrieved_candidates(sb_docs, "step_back")


# ══════════════════════════════════════════════════════════════════════════════
# Now run the full chain with each technique and compare final rankings
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n" + "="*65)
print("  FULL CHAIN COMPARISON: Final rankings per technique")
print("="*65)

for technique in ["baseline", "multi_query", "hyde", "step_back"]:
    print(f"\n\n── RANKING via {technique.upper()} ──────────────────────────────")
    chain = build_translated_chain(technique=technique)
    result = chain.invoke({"job_description": JOB_DESCRIPTION})
    # Print just the first 600 chars to keep output manageable
    print(result[:600])
    print("  [... truncated for comparison]")

print("\n\nDone. Compare the RANK 1 candidates across all four techniques.")
print("If they differ — that tells you retrieval was the limiting factor.")
print("If they're the same — baseline retrieval was already good enough.")
