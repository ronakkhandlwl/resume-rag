# src/retriever.py
import os
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

load_dotenv()

CHROMA_DIR  = "chroma_db"
COLLECTION  = "resumes"


def get_retriever(k: int = 6):
    """
    Returns a LangChain retriever backed by ChromaDB.

    k=6 means we fetch 6 chunks. We deliberately fetch MORE than
    the 3 candidates we want to show — because multiple chunks can
    come from the same resume. The LLM will reason across all chunks
    and pick the best 3 candidates.

    search_type options:
      "similarity"   — pure vector similarity (default)
      "mmr"          — Maximum Marginal Relevance: balances similarity
                       WITH diversity. Avoids returning 6 chunks that
                       all say the same thing about one candidate.
    """
    embeddings = OllamaEmbeddings(                      # ← changed
        model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )

    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )

    retriever = store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,               # number of chunks to return
            "fetch_k": k * 3,     # MMR: pool to fetch before re-ranking for diversity
            "lambda_mult": 0.7,   # MMR diversity weight: 1.0 = pure similarity, 0.0 = pure diversity
        }
    )
    return retriever


def format_chunks_for_prompt(docs: list) -> str:
    """
    Converts a list of Document chunks into a readable string
    the LLM can process. Groups chunks by candidate name.

    This is a critical step — how you format context for the LLM
    directly affects the quality of its output.
    """
    # Group chunks by candidate
    from collections import defaultdict
    candidate_chunks = defaultdict(list)
    for doc in docs:
        name = doc.metadata.get("candidate_name", "Unknown")
        candidate_chunks[name].append(doc.page_content)

    # Format each candidate's chunks together
    formatted = []
    for i, (candidate, chunks) in enumerate(candidate_chunks.items(), 1):
        combined_text = "\n---\n".join(chunks)
        formatted.append(
            f"CANDIDATE {i}: {candidate}\n"
            f"{'='*40}\n"
            f"{combined_text}\n"
        )

    return "\n\n".join(formatted)
