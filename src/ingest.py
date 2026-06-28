# src/ingest.py
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

load_dotenv()

CHROMA_DIR = "chroma_db"          # where ChromaDB persists to disk
COLLECTION  = "resumes"           # name of the collection inside ChromaDB


# ── 1. LOAD ──────────────────────────────────────────────────────────────────

def load_resumes(resume_dir: str = "resumes/") -> list:
    loader = DirectoryLoader(
        resume_dir,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} pages from '{resume_dir}'")
    return documents


# ── 2. CHUNK ─────────────────────────────────────────────────────────────────

def chunk_documents(documents: list,
                    chunk_size: int = 800,
                    chunk_overlap: int = 150) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    # Enrich metadata — we'll use this for filtering in Phase 6
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        chunk.metadata["candidate_name"] = (
            os.path.basename(source).replace(".pdf", "")
        )

    print(f"Split into {len(chunks)} chunks "
          f"(avg {sum(len(c.page_content) for c in chunks)//len(chunks)} chars each)")
    return chunks


def _get_embeddings():                                  # ← new helper
    return OllamaEmbeddings(
        model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )


# ── 3. EMBED + STORE ─────────────────────────────────────────────────────────

def build_vector_store(chunks: list) -> Chroma:
    """
    Embeds every chunk and stores it in ChromaDB.

    What happens here step by step:
      1. Chroma takes each chunk's text
      2. Sends it to Gemini's embedding API  →  gets back a vector
      3. Stores (vector + original text + metadata) together on disk

    This only needs to run ONCE. After that, the DB persists in chroma_db/.
    """
    embeddings = _get_embeddings()

    print(f"\nEmbedding {len(chunks)} chunks into ChromaDB...")
    print("(This calls the Gemini API once per batch — may take 20-60 seconds)")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION,
        persist_directory=CHROMA_DIR,   # saves to disk so you don't re-embed every run
    )

    count = vector_store._collection.count()
    print(f"Done. ChromaDB now contains {count} vectors in '{CHROMA_DIR}/'")
    return vector_store


# ── 4. LOAD EXISTING STORE (skip re-embedding) ───────────────────────────────

def load_vector_store() -> Chroma:
    """
    Load an already-built ChromaDB from disk.
    Use this after the first run — no API calls needed.
    """
    embeddings = _get_embeddings()
    vector_store = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    count = vector_store._collection.count()
    print(f"Loaded existing ChromaDB: {count} vectors from '{CHROMA_DIR}/'")
    return vector_store


# ── 5. FULL PIPELINE ─────────────────────────────────────────────────────────

def run_ingestion(resume_dir: str = "resumes/",
                  force_rebuild: bool = False) -> Chroma:
    """
    Main entry point. Skips re-embedding if DB already exists,
    unless force_rebuild=True.
    """
    db_exists = os.path.exists(CHROMA_DIR) and os.listdir(CHROMA_DIR)

    if db_exists and not force_rebuild:
        print(f"ChromaDB already exists at '{CHROMA_DIR}/'. Loading it.")
        print("Pass force_rebuild=True to re-embed from scratch.\n")
        return load_vector_store()

    documents = load_resumes(resume_dir)
    if not documents:
        raise FileNotFoundError(f"No PDFs found in '{resume_dir}'")

    chunks = chunk_documents(documents)
    return build_vector_store(chunks)
