# src/chain.py
import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from src.retriever import get_retriever, format_chunks_for_prompt

load_dotenv()


# ── 1. THE PROMPT ─────────────────────────────────────────────────────────────
#
# This is the most important part of the chain.
# The prompt is what turns raw chunks into structured, useful output.
# Study it carefully — small wording changes make a big difference.

RESUME_RANKING_PROMPT = ChatPromptTemplate.from_template("""
You are an expert technical recruiter. Your job is to evaluate candidates
against a job description and provide a clear, structured ranking.

JOB DESCRIPTION:
{job_description}

CANDIDATE RESUMES:
{context}

TASK:
Analyze the candidates above against the job description.
Return your response in EXACTLY this format for the top 3 candidates:

RANK 1: [Candidate Name]
Match Score: [X/10]
Strengths:
- [specific strength from their resume]
- [specific strength from their resume]
Gaps:
- [skill or experience missing]
Overall: [2-3 sentence summary of fit]

RANK 2: [Candidate Name]
Match Score: [X/10]
Strengths:
- [specific strength]
- [specific strength]
Gaps:
- [gap]
Overall: [2-3 sentence summary]

RANK 3: [Candidate Name]
Match Score: [X/10]
Strengths:
- [specific strength]
- [specific strength]
Gaps:
- [gap]
Overall: [2-3 sentence summary]

Be specific — reference actual skills, years of experience, and projects
mentioned in the resumes. Do not invent information not present in the text.
""")


# ── 2. THE LLM ────────────────────────────────────────────────────────────────

def get_llm(temperature: float = 0.2):
    return ChatOllama(                                  # ← changed
        model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=temperature,
    )


# ── 3. THE LCEL CHAIN ─────────────────────────────────────────────────────────
#
# Read this like a pipeline:
#
#   Input: {"job_description": "..."}
#       ↓
#   RunnablePassthrough()  →  passes job_description through unchanged
#   RunnableLambda(...)    →  retrieves chunks AND formats them into context
#       ↓
#   RESUME_RANKING_PROMPT  →  fills {job_description} and {context} into template
#       ↓
#   LLM                    →  generates the ranking
#       ↓
#   StrOutputParser()      →  extracts the text string from the LLM response object

def build_rag_chain():
    retriever = get_retriever(k=6)
    llm       = get_llm()

    # This lambda does two things in one step:
    # 1. Retrieves relevant chunks using the job description
    # 2. Formats them into a single context string for the prompt
    def retrieve_and_format(inputs: dict) -> dict:
        job_description = inputs["job_description"]
        docs = retriever.invoke(job_description)
        return {
            "job_description": job_description,
            "context": format_chunks_for_prompt(docs),
        }

    chain = (
        RunnableLambda(retrieve_and_format)   # retrieve + format
        | RESUME_RANKING_PROMPT               # fill prompt template
        | llm                                 # generate ranking
        | StrOutputParser()                   # extract text
    )

    return chain


# ── 4. DEBUG VERSION — see what the retriever found ──────────────────────────
#
# Always have a debug mode. When results look wrong, you need to know
# whether the problem is in retrieval or in the LLM's reasoning.

def build_debug_chain():
    retriever = get_retriever(k=6)

    def retrieve_and_format_debug(inputs: dict) -> dict:
        job_description = inputs["job_description"]
        docs = retriever.invoke(job_description)

        print("\n── DEBUG: Retrieved chunks ──────────────────────────────")
        for i, doc in enumerate(docs):
            print(f"\n  Chunk {i+1}: {doc.metadata.get('candidate_name')} "
                  f"(page {doc.metadata.get('page')})")
            print(f"  {doc.page_content[:200].replace(chr(10), ' ')}...")
        print(f"\n  Total chunks retrieved: {len(docs)}")
        print("─────────────────────────────────────────────────────────\n")

        return {
            "job_description": job_description,
            "context": format_chunks_for_prompt(docs),
        }

    return retrieve_and_format_debug   # return just the retrieval step for inspection


# Add to bottom of src/chain.py

from src.query_translation import (
    multi_query_retriever,
    hyde_retriever,
    step_back_retriever,
)


def build_translated_chain(technique: str = "multi_query"):
    """
    Same chain as Phase 4 but with query translation plugged in before retrieval.

    technique options: "multi_query" | "hyde" | "step_back" | "baseline"
    """
    from src.retriever import get_retriever, format_chunks_for_prompt

    retriever = get_retriever(k=5)
    llm = get_llm()

    def retrieve_with_translation(inputs: dict) -> dict:
        jd = inputs["job_description"]

        if technique == "multi_query":
            docs = multi_query_retriever(jd, retriever, n_queries=4)
        elif technique == "hyde":
            docs = hyde_retriever(jd, retriever)
        elif technique == "step_back":
            docs = step_back_retriever(jd, retriever)
        else:
            # baseline: plain retrieval from Phase 4
            docs = retriever.invoke(jd)

        return {
            "job_description": jd,
            "context": format_chunks_for_prompt(docs),
        }

    chain = (
        RunnableLambda(retrieve_with_translation)
        | RESUME_RANKING_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain

# Add to bottom of src/chain.py

from src.reranker import rerank_with_explanation
from src.crag import crag_retrieve, RetrievalQuality
from src.query_translation import multi_query_retriever


# Prompt variants for different CRAG quality levels
LOW_CONFIDENCE_PROMPT = ChatPromptTemplate.from_template("""
You are an expert technical recruiter.

WARNING: The resume database returned LIMITED relevant matches for this role.
The candidates below may not be strong fits. Rank them honestly and clearly
flag where they fall short.

JOB DESCRIPTION:
{job_description}

AVAILABLE CANDIDATES (partial match):
{context}

Rank the available candidates but be explicit about their gaps.
Start your response with: "⚠ Limited matches found — these are the closest candidates available:"

Then use the same RANK 1/2/3 format as usual.
""")

NO_MATCH_RESPONSE = """
⚠ No suitable candidates found in the resume database for this role.

The system retrieved resumes but none contained skills or experience
relevant to your job description after quality checking.

Suggestions:
  1. Try broadening the job description — remove specific tool names
  2. Check if resumes covering this domain have been ingested
  3. Use force_rebuild=True to re-index if you've added new resumes
"""


def build_advanced_chain(use_multi_query: bool = True):
    """
    The full production-quality chain combining:
      - Multi-query retrieval (Phase 5)
      - Cross-encoder reranking
      - CRAG quality gating

    Pipeline:
      Job description
          ↓
      Multi-query → 4 queries → retrieve → RRF merge
          ↓
      Cross-encoder reranker → scores and reorders
          ↓
      CRAG grader → labels each chunk relevant/not
          ↓
      Quality gate → GOOD / PARTIAL / BAD
          ↓
      LLM generation (with appropriate prompt for quality level)
    """
    from src.retriever import get_retriever, format_chunks_for_prompt

    retriever = get_retriever(k=6)
    llm       = get_llm()

    def full_pipeline(inputs: dict) -> str:
        jd = inputs["job_description"]

        # Step 1: Retrieve (with or without multi-query)
        print("\n── Step 1: Retrieval ─────────────────────────────────────")
        if use_multi_query:
            docs = multi_query_retriever(jd, retriever, n_queries=4)
        else:
            docs = retriever.invoke(jd)
        print(f"  Retrieved {len(docs)} chunks")

        # Step 2: Rerank
        print("\n── Step 2: Reranking ─────────────────────────────────────")
        rerank_fn = lambda q, d: rerank_with_explanation(q, d, top_n=6)
        docs = rerank_fn(jd, docs)

        # Step 3: CRAG quality gate
        print("\n── Step 3: CRAG quality check ────────────────────────────")
        final_docs, quality, log = crag_retrieve(
            query=jd,
            retriever=retriever,
            rerank_fn=None,        # already reranked above
            max_retries=1,
        )

        # Override with our already-reranked docs if quality is good
        if quality != RetrievalQuality.BAD and docs:
            final_docs = docs

        # Step 4: Generate with quality-aware prompt
        print(f"\n── Step 4: Generation (quality={quality.value}) ──────────")

        if quality == RetrievalQuality.BAD:
            return NO_MATCH_RESPONSE

        context = format_chunks_for_prompt(final_docs)

        if quality == RetrievalQuality.PARTIAL:
            prompt  = LOW_CONFIDENCE_PROMPT
        else:
            prompt  = RESUME_RANKING_PROMPT

        chain   = prompt | llm | StrOutputParser()
        return chain.invoke({
            "job_description": jd,
            "context": context,
        })

    from langchain_core.runnables import RunnableLambda
    return RunnableLambda(full_pipeline)
