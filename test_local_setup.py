# test_local_setup.py
import os
from dotenv import load_dotenv
load_dotenv()

# Test Ollama is running
import requests
resp = requests.get(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434") + "/api/tags")
models = [m["name"] for m in resp.json().get("models", [])]
print(f"Ollama running: yes")
print(f"Available models: {models}")

# Test embedding model
from langchain_ollama import OllamaEmbeddings
emb = OllamaEmbeddings(model="nomic-embed-text")
vec = emb.embed_query("Python developer with 5 years experience")
print(f"Embedding works: {len(vec)} dimensions")

# Test LLM
from langchain_ollama import ChatOllama
llm = ChatOllama(model=os.getenv("OLLAMA_MODEL", "qwen3:8b"))
resp = llm.invoke("Reply with exactly: local setup complete")
print(f"LLM response: {resp.content}")

print("\nAll good — run main.py")