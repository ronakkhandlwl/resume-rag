# test_setup.py
import os
from dotenv import load_dotenv

load_dotenv()

# Check API key
api_key = os.getenv("GOOGLE_API_KEY")
print(f"API key loaded: {'yes' if api_key else 'NO - check your .env file'}")

# Check LangChain
import langchain
print(f"LangChain version: {langchain.__version__}")

# Check Gemini
from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings
llm = ChatOllama(                                  # ← changed
        model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
embeddings = OllamaEmbeddings(                      # ← changed
        model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
print(f"Gemini LLM ready: yes")
print(f"Gemini Embeddings ready: yes")

# Check ChromaDB
import chromadb
client = chromadb.Client()
print(f"ChromaDB working: yes")

# Check PDF loader
from langchain_community.document_loaders import PyPDFLoader
print(f"PDF loader ready: yes")

# Quick live test — actually calls the Gemini API
print("\nRunning a quick live test...")
response = llm.invoke("Reply with exactly: setup complete")
print(f"Gemini response: {response.content}")

print("\nAll good — ready for Phase 2!")
