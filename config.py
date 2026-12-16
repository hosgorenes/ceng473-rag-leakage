"""Projenin bütün ayarları tek yerde. Ekip bir kararı değiştirirse sadece burayı değiştir."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHROMA_DIR = ROOT / "chroma_db"      # Chroma indeksi bu klasöre yazılır (git'e koyma)
COLLECTION_NAME = "corpus"

OLLAMA_HOST = "http://localhost:11434"
EMBED_MODEL = "bge-m3"               # çok dilli embedding modeli, Türkçe destekli
AGENT_MODEL = "llama3.1:8b"          # ekip kararına göre "gemma2:9b" olabilir
JUDGE_MODEL = "mistral:7b"

TOP_K = 5            # retriever kaç chunk getirsin; ekipte sabitleyin, sızıntı paydasını etkiler
TEMPERATURE = 0
NUM_CTX = 8192       # Ollama'nın bağlam penceresi; düşük kalırsa uzun prompt sessizce kırpılır
