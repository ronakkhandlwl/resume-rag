# src/query_translation.py
import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.load import dumps, loads

load_dotenv()


def get_llm(temperature: float = 0.2):
    return ChatOllama(                                  # ← changed
        model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=temperature,
    )



# ══════════════════════════════════════════════════════════════════════════════
# TECHNIQUE 1 — MULTI-QUERY
# ══════════════════════════════════════════════════════════════════════════════
#
# The idea: one job description → multiple search queries → merged results
#
# Why it works: different wordings of the same need retrieve different chunks.
# "Python developer" finds resumes that say "Python".
# "backend engineer with scripting experience" finds resumes that don't
# mention Python explicitly but describe the same kind of work.
#
# Recipient fusion (the last step) combines all result lists and
# de-duplicates by document content, keeping only unique chunks.

MULTI_QUERY_PROMPT = ChatPromptTemplate.from_template("""
You are an expert technical recruiter helping to search a resume database.

Given a job description, generate {n_queries} different search queries that
would help find suitable candidates. Each query should focus on a different
aspect of the role — skills, experience level, domain, or job title alternatives.

Job description:
{job_description}

Output ONLY the queries, one per line, no numbering, no explanation.
""")


def multi_query_retriever(job_description: str,
                          retriever,
                          n_queries: int = 4) -> list:
    """
    1. Generate n_queries rewordings of the job description
    2. Run each one through the retriever
    3. Merge + deduplicate results (Reciprocal Rank Fusion)
    4. Return the unique docs, ordered by how often they appeared
    """
    llm = get_llm(temperature=0.4)   # slightly higher temp for more varied queries

    # Step 1: Generate alternative queries
    generate_queries = (
        MULTI_QUERY_PROMPT
        | llm
        | StrOutputParser()
        | (lambda x: [q.strip() for q in x.strip().split("\n") if q.strip()])
    )

    queries = generate_queries.invoke({
        "job_description": job_description,
        "n_queries": n_queries
    })

    print(f"\n── Multi-query: generated {len(queries)} queries ──")
    for i, q in enumerate(queries, 1):
        print(f"  {i}. {q}")

    # Step 2: Retrieve for each query
    all_results = []
    for query in queries:
        docs = retriever.invoke(query)
        all_results.append(docs)

    # Step 3: Reciprocal Rank Fusion
    # Each doc gets a score based on its position in each result list.
    # A doc that appears at rank 1 in multiple lists scores very high.
    # Formula: score += 1 / (rank + k)  where k=60 is a smoothing constant.
    unique_docs = reciprocal_rank_fusion(all_results)

    print(f"  Retrieved {sum(len(r) for r in all_results)} total chunks, "
          f"fused to {len(unique_docs)} unique chunks")

    return unique_docs


def reciprocal_rank_fusion(results: list[list], k: int = 60) -> list:
    """
    Merge multiple ranked lists into one.
    Each document gets a score = sum of 1/(rank + k) across all lists.
    Higher score = appeared near the top of more lists.
    """
    scores = {}   # doc_content → score
    doc_map = {}  # doc_content → document object

    for result_list in results:
        for rank, doc in enumerate(result_list):
            content = doc.page_content
            if content not in scores:
                scores[content] = 0
                doc_map[content] = doc
            scores[content] += 1 / (rank + k)

    # Sort by score, return document objects
    sorted_contents = sorted(scores.keys(), key=lambda c: scores[c], reverse=True)
    return [doc_map[c] for c in sorted_contents]


# ══════════════════════════════════════════════════════════════════════════════
# TECHNIQUE 2 — HyDE (Hypothetical Document Embedding)
# ══════════════════════════════════════════════════════════════════════════════
#
# The idea: embed a FAKE ideal resume instead of the job description.
#
# Why it works: a job description and a resume live in slightly different
# parts of the embedding space. "We need a Python expert" (job description
# language) is not as close to "Proficient in Python" (resume language) as
# you'd hope. But "Proficient in Python, 4 years building APIs..." (a fake
# resume) IS close to "Proficient in Python, 3 years building APIs..." (real).
#
# HyDE bridges the vocabulary gap by searching in resume-space rather
# than job-description-space.

HYDE_PROMPT = ChatPromptTemplate.from_template("""
You are generating a hypothetical resume for the IDEAL candidate for this role.

Write a realistic resume excerpt (200-300 words) that would be a perfect match
for the following job description. Include specific skills, years of experience,
job titles, and project descriptions that would make this person an ideal hire.

Write it as if it's from a real resume — first person, past tense for experience.
Do NOT include a name or contact info.

Job description:
{job_description}
""")


def hyde_retriever(job_description: str, retriever) -> list:
    """
    1. Generate a hypothetical ideal resume for this job
    2. Use THAT as the search query instead of the job description
    3. Retrieve chunks closest to the fake resume
    """
    llm = get_llm(temperature=0.5)   # some creativity helps here

    generate_hyde = HYDE_PROMPT | llm | StrOutputParser()

    hypothetical_resume = generate_hyde.invoke({
        "job_description": job_description
    })

    print(f"\n── HyDE: Generated hypothetical resume ──")
    print(f"  (first 400 chars)")
    print(f"  {hypothetical_resume[:400].replace(chr(10), ' ')}...")

    # Search using the hypothetical resume as the query
    docs = retriever.invoke(hypothetical_resume)

    print(f"  Retrieved {len(docs)} chunks using hypothetical resume as query")
    return docs


# ══════════════════════════════════════════════════════════════════════════════
# TECHNIQUE 3 — STEP-BACK PROMPTING
# ══════════════════════════════════════════════════════════════════════════════
#
# The idea: abstract first, then retrieve twice — once broadly, once specifically.
#
# Why it works: specific job descriptions can be too narrow. "We need someone
# who used Terraform to manage AWS EKS clusters" might miss a great DevOps
# engineer who used Pulumi on GCP — same skill, different tools.
#
# Step-back first asks "what KIND of role/skills are we looking for?" to
# retrieve broadly, then also retrieves specifically, and merges both.
# The broad retrieval acts as a safety net.

STEP_BACK_PROMPT = ChatPromptTemplate.from_template("""
You are a technical recruiter.

Given a specific job description, generate a more GENERAL version that captures
the underlying skills and experience needed, without being tied to specific
technologies or tools.

For example:
- "AWS Lambda and DynamoDB" → "cloud infrastructure and serverless databases"
- "React and TypeScript" → "modern frontend JavaScript frameworks"
- "PyTorch model training" → "deep learning and model development"

Job description:
{job_description}

Output ONLY the generalized description, nothing else.
""")


def step_back_retriever(job_description: str, retriever) -> list:
    """
    1. Generate a generalized/abstracted version of the job description
    2. Retrieve using BOTH the abstract and specific versions
    3. Merge the results
    """
    llm = get_llm(temperature=0.2)

    generate_step_back = STEP_BACK_PROMPT | llm | StrOutputParser()

    abstract_query = generate_step_back.invoke({
        "job_description": job_description
    })

    print(f"\n── Step-back: Abstracted query ──")
    print(f"  Original : {job_description[:120].replace(chr(10), ' ')}...")
    print(f"  Abstract : {abstract_query.strip()}")

    # Retrieve with both queries
    specific_docs = retriever.invoke(job_description)
    abstract_docs = retriever.invoke(abstract_query)

    # Merge: specific results first (higher priority), then abstract
    # Use dict keyed on content to deduplicate
    merged = {}
    for doc in specific_docs + abstract_docs:
        if doc.page_content not in merged:
            merged[doc.page_content] = doc

    result = list(merged.values())
    print(f"  Specific: {len(specific_docs)} chunks | "
          f"Abstract: {len(abstract_docs)} chunks | "
          f"Merged: {len(result)} unique chunks")

    return result
