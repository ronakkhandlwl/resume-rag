# src/crag.py
"""
CRAG — Corrective Retrieval Augmented Generation.

Standard RAG blindly sends whatever it retrieved to the LLM.
CRAG adds a quality gate: before generating, evaluate whether
the retrieved documents are actually relevant to the query.

Three outcomes:
  GOOD    → retrieved docs are relevant → proceed to generation
  PARTIAL → some docs relevant, some not → filter, then generate
  BAD     → nothing relevant retrieved   → try web fallback or tell user

For our resume sorter:
  GOOD    → rank and explain candidates normally
  PARTIAL → warn user that match quality is low, rank anyway
  BAD     → tell user honestly: no suitable candidates found
"""
import os
from enum import Enum
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


class RetrievalQuality(Enum):
    GOOD    = "good"
    PARTIAL = "partial"
    BAD     = "bad"


# ── Relevance grader prompt ───────────────────────────────────────────────────
#
# This is a binary classifier: for each chunk, is it relevant to the query?
# We use a structured yes/no output to make parsing reliable.

RELEVANCE_GRADER_PROMPT = ChatPromptTemplate.from_template("""
You are evaluating whether a resume chunk is relevant to a job description.

Job description:
{query}

Resume chunk:
{document}

Is this resume chunk relevant to the job description?
A chunk is relevant if it contains skills, experience, or background
that would help evaluate this candidate for the role.

Answer with ONLY one word: "yes" or "no"
""")


def grade_document(query: str, doc, llm) -> bool:
    """
    Returns True if the document is relevant to the query.
    Uses the LLM as a binary relevance classifier.
    """
    grader = RELEVANCE_GRADER_PROMPT | llm | StrOutputParser()
    result = grader.invoke({
        "query": query,
        "document": doc.page_content[:600],  # truncate to save tokens
    })
    return result.strip().lower().startswith("yes")


def evaluate_retrieval(query: str, docs: list,
                       relevance_threshold: float = 0.5) -> tuple:
    """
    Grade all retrieved documents and determine overall retrieval quality.

    Args:
        query:               the job description
        docs:                retrieved documents
        relevance_threshold: fraction of docs that must be relevant for GOOD

    Returns:
        (RetrievalQuality, relevant_docs, grades)
        where grades is a list of (doc, is_relevant) tuples
    """
    if not docs:
        return RetrievalQuality.BAD, [], []

    llm = ChatOllama(                                  # ← changed
        model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0,
    )

    print(f"\n  CRAG: Grading {len(docs)} retrieved chunks...")
    grades = []
    for doc in docs:
        is_relevant = grade_document(query, doc, llm)
        candidate   = doc.metadata.get("candidate_name", "Unknown")
        grades.append((doc, is_relevant))
        print(f"    {'✓' if is_relevant else '✗'} {candidate}: "
              f"{'relevant' if is_relevant else 'not relevant'}")

    relevant_docs = [doc for doc, ok in grades if ok]
    relevant_frac = len(relevant_docs) / len(docs)

    print(f"  CRAG: {len(relevant_docs)}/{len(docs)} chunks relevant "
          f"({relevant_frac:.0%})")

    if relevant_frac >= relevance_threshold:
        quality = RetrievalQuality.GOOD
    elif relevant_frac > 0:
        quality = RetrievalQuality.PARTIAL
    else:
        quality = RetrievalQuality.BAD

    print(f"  CRAG: Retrieval quality → {quality.value.upper()}")
    return quality, relevant_docs, grades


# ── Fallback strategies ───────────────────────────────────────────────────────

def broaden_query(job_description: str) -> str:
    """
    When retrieval is BAD, try to broaden the query.
    Strips specific tool names to focus on transferable skills.
    """
    llm = ChatOllama(                                  # ← changed
        model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.2,
    )

    broaden_prompt = ChatPromptTemplate.from_template("""
    This job description returned no relevant candidates from our resume database.
    Rewrite it to be broader — remove specific tool/technology names and focus
    on the underlying skills and experience level instead.

    Original job description:
    {job_description}

    Output ONLY the broadened description, no explanation.
    """)

    chain = broaden_prompt | llm | StrOutputParser()
    return chain.invoke({"job_description": job_description})


# ── CRAG pipeline ─────────────────────────────────────────────────────────────

def crag_retrieve(query: str,
                  retriever,
                  rerank_fn=None,
                  max_retries: int = 1) -> tuple:
    """
    Full CRAG retrieval pipeline:

    1. Retrieve documents
    2. Rerank (if rerank_fn provided)
    3. Grade relevance
    4. If BAD → broaden query → retry (up to max_retries times)
    5. Return (docs, quality) for the chain to decide how to respond

    Args:
        query:       job description
        retriever:   LangChain retriever object
        rerank_fn:   optional function (query, docs) → docs
        max_retries: how many times to retry with a broadened query

    Returns:
        (final_docs, final_quality, attempt_log)
    """
    attempt_log = []

    for attempt in range(max_retries + 1):
        if attempt > 0:
            print(f"\n  CRAG: Retry {attempt} with broadened query...")
            query = broaden_query(query)
            print(f"  Broadened query: {query[:150]}...")

        # Retrieve
        docs = retriever.invoke(query)

        # Rerank if we have a reranker
        if rerank_fn and docs:
            docs = rerank_fn(query, docs)

        # Grade
        quality, relevant_docs, grades = evaluate_retrieval(query, docs)

        attempt_log.append({
            "attempt": attempt + 1,
            "query_preview": query[:80],
            "total_docs": len(docs),
            "relevant_docs": len(relevant_docs),
            "quality": quality,
        })

        if quality != RetrievalQuality.BAD:
            # Good enough — use relevant docs if PARTIAL, all docs if GOOD
            final_docs = relevant_docs if quality == RetrievalQuality.PARTIAL else docs
            return final_docs, quality, attempt_log

    # Exhausted retries — return whatever we have with BAD quality signal
    return relevant_docs, RetrievalQuality.BAD, attempt_log
