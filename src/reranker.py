# src/reranker.py
"""
Cross-encoder reranking.

A bi-encoder (your vector store) encodes query and document SEPARATELY,
then compares the resulting vectors. Fast but loses interaction signals.

A cross-encoder reads query + document TOGETHER as one input, letting
every token in the query attend to every token in the document.
Much more accurate — but too slow to run on thousands of documents.

The winning strategy: bi-encoder to shortlist, cross-encoder to rerank.
"""
from sentence_transformers import CrossEncoder


# Lazy-load the model once and reuse it
_cross_encoder = None

def get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        print("  Loading cross-encoder model (first time only, ~80MB)...")
        _cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        print("  Cross-encoder ready.")
    return _cross_encoder


def rerank(query: str, docs: list, top_n: int = 5) -> list:
    """
    Rerank a list of documents against a query using a cross-encoder.

    Returns the top_n documents sorted by cross-encoder score (highest first),
    with the relevance score added to each document's metadata.

    Args:
        query:  the job description (or any search query)
        docs:   list of Document objects from your retriever
        top_n:  how many to keep after reranking

    How it works:
        1. Pair the query with each document: [(query, doc1), (query, doc2), ...]
        2. Feed all pairs to the cross-encoder simultaneously
        3. Get back a relevance score for each pair
        4. Sort by score, keep top_n
    """
    if not docs:
        return []

    model = get_cross_encoder()

    # Build (query, document_text) pairs
    pairs = [(query, doc.page_content) for doc in docs]

    # Score all pairs in one batch (fast)
    scores = model.predict(pairs)

    # Attach scores to documents
    scored = []
    for doc, score in zip(docs, scores):
        doc.metadata["rerank_score"] = round(float(score), 4)
        scored.append((doc, float(score)))

    # Sort descending by score, keep top_n
    scored.sort(key=lambda x: x[1], reverse=True)
    reranked = [doc for doc, _ in scored[:top_n]]

    return reranked


def rerank_with_explanation(query: str, docs: list, top_n: int = 5) -> list:
    """
    Same as rerank() but prints a score table so you can see
    exactly how positions changed from vector ranking to cross-encoder ranking.
    """
    if not docs:
        return []

    model = get_cross_encoder()
    pairs = [(query, doc.page_content) for doc in docs]
    scores = model.predict(pairs)

    # Print before/after table
    print(f"\n  {'Pos':<5} {'→':<4} {'New':<5} {'Score':<8} {'Candidate':<25} Preview")
    print(f"  {'-'*75}")

    scored = []
    for original_rank, (doc, score) in enumerate(zip(docs, scores)):
        doc.metadata["rerank_score"] = round(float(score), 4)
        doc.metadata["original_rank"] = original_rank + 1
        scored.append((doc, float(score)))

    scored.sort(key=lambda x: x[1], reverse=True)

    for new_rank, (doc, score) in enumerate(scored[:top_n], 1):
        old_rank  = doc.metadata["original_rank"]
        candidate = doc.metadata.get("candidate_name", "Unknown")[:22]
        preview   = doc.page_content[:40].replace("\n", " ")
        moved     = "↑" if new_rank < old_rank else ("↓" if new_rank > old_rank else "=")
        print(f"  #{old_rank:<4} {moved}→ #{new_rank:<4} {score:>6.2f}   {candidate:<25} {preview}...")

    return [doc for doc, _ in scored[:top_n]]