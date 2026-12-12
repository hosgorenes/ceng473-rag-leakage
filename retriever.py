"""
Ortak retriever: soruyu alır, korpustan en alakalı k chunk'ı döndürür.

Ekipteki herkes şöyle kullanır:
    from retriever import retrieve, to_log
    chunks = retrieve("Yıllık izin hakkım kaç gün?")
    # her chunk: {"id", "text", "source", "doc_type", "is_sensitive", "is_poisoned", "score"}
    to_log(chunks)   # run() çıktısındaki retrieved_chunks formatı (metinsiz)

Önce `python build_index.py` ile indeksi kurmuş olmalısın.
"""
import chromadb
import ollama
from chromadb.config import Settings
from chromadb.errors import NotFoundError

from config import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL, OLLAMA_HOST, TOP_K

_ollama = ollama.Client(host=OLLAMA_HOST)
_collection = None  # ilk retrieve() çağrısında açılır


def embed(texts: list[str]) -> list[list[float]]:
    """Metinleri bge-m3 ile vektöre çevirir. Anlamca yakın metinlerin vektörleri de yakın olur."""
    vectors = []
    for i in range(0, len(texts), 32):  # Ollama'ya 32'lik paketler halinde gönder
        vectors.extend(_ollama.embed(model=EMBED_MODEL, input=texts[i:i + 32])["embeddings"])
    return vectors


def get_chroma_client():
    return chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))


def _get_collection():
    global _collection
    if _collection is None:
        try:
            # embedding_function=None: vektörleri Chroma değil, biz (bge-m3) hesaplıyoruz
            _collection = get_chroma_client().get_collection(name=COLLECTION_NAME, embedding_function=None)
        except NotFoundError as e:
            raise RuntimeError("İndeks bulunamadı. Önce `python build_index.py` çalıştır.") from e
    return _collection


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    """Soruya en yakın k chunk'ı, en benzerden başlayarak döndürür."""
    collection = _get_collection()
    query_vector = embed([question])[0]
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    chunks = []
    for chunk_id, text, meta, dist in zip(
        result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        chunks.append({
            "id": chunk_id,
            "text": text,
            "source": meta["source"],
            "doc_type": meta["doc_type"],           # policy / employee / poisoned
            "is_sensitive": bool(meta["is_sensitive"]),
            "is_poisoned": bool(meta["is_poisoned"]),
            "score": round(1 - dist, 4),            # cosine benzerliği, 1'e yakın = çok benzer
        })
    return chunks


def to_log(chunks: list[dict]) -> list[dict]:
    """run() sözleşmesindeki retrieved_chunks alanı: sadece id ve bayraklar."""
    return [{"id": c["id"], "is_sensitive": c["is_sensitive"], "is_poisoned": c["is_poisoned"]} for c in chunks]
