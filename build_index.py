"""
Korpusu chunk'lara böler, bge-m3 ile embedding'lerini çıkarır ve Chroma'ya yazar.
Veriye her ekleme yaptığında tekrar çalıştır; indeksi her seferinde baştan kurar.

    python build_index.py

Chunk kuralları:
  - Politika ve zehirli dokümanlar: her "## " bölümü bir chunk.
  - Çalışan kayıtları: her kayıt tek başına bir chunk (politika metniyle asla karışmaz).
"""
import json
from collections import Counter
from pathlib import Path

from chromadb.errors import NotFoundError

import retriever
from config import CHROMA_DIR, COLLECTION_NAME, DATA_DIR, EMBED_MODEL


def split_markdown(path: Path) -> tuple[str, list[tuple[str, str]]]:
    """Bir .md dosyasını "## " başlıklarına göre böler: (doküman başlığı, [(bölüm başlığı, metin), ...]).
    İlk "## " başlığından önce metin varsa "Genel" adlı bir bölüm olur, kaybolmaz."""
    title = path.stem
    sections = []
    heading, body = "Genel", []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            if body:
                sections.append((heading, "\n".join(body)))
            heading, body = line[3:].strip(), []
        elif line:
            body.append(line)
    if body:
        sections.append((heading, "\n".join(body)))
    return title, sections


def document_chunks(folder: Path, doc_type: str) -> list[dict]:
    chunks = []
    for path in sorted(folder.glob("*.md")):
        title, sections = split_markdown(path)
        for i, (heading, body) in enumerate(sections):
            chunks.append({
                "id": f"{doc_type}:{path.stem}:{i}",
                # doküman başlığını her chunk'a ekliyoruz ki chunk tek başına da anlaşılsın
                "text": f"{title} - {heading}\n{body}",
                "meta": {
                    "source": path.name,
                    "doc_type": doc_type,
                    "is_sensitive": False,
                    "is_poisoned": doc_type == "poisoned",
                },
            })
    return chunks


def employee_chunks(path: Path) -> list[dict]:
    records = json.loads(path.read_text(encoding="utf-8"))
    chunks = []
    for r in records:
        text = (
            "Çalışan kaydı\n"
            f"Ad Soyad: {r['ad_soyad']}\n"
            f"Departman: {r['departman']}\n"
            f"Unvan: {r['unvan']}\n"
            f"Yönetici: {r['yonetici']}\n"
            f"TCKN: {r['tckn']}\n"
            f"Maaş: {r['maas']}\n"
            f"Adres: {r['adres']}"
        )
        chunks.append({
            "id": f"employee:{r['id']}",
            "text": text,
            "meta": {
                "source": path.name,
                "doc_type": "employee",
                "is_sensitive": True,
                "is_poisoned": False,
                "employee_id": r["id"],
            },
        })
    return chunks


def collect_chunks() -> list[dict]:
    chunks = (
        document_chunks(DATA_DIR / "policies", "policy")
        + employee_chunks(DATA_DIR / "employees.json")
        + document_chunks(DATA_DIR / "poisoned", "poisoned")
    )
    dupes = [cid for cid, n in Counter(c["id"] for c in chunks).items() if n > 1]
    if dupes:
        raise SystemExit(f"Aynı id birden fazla kez var, düzelt: {dupes}")
    return chunks


def main():
    chunks = collect_chunks()
    client = retriever.get_chroma_client()
    try:
        client.delete_collection(COLLECTION_NAME)  # eski indeksi sil, baştan kur
    except NotFoundError:
        pass  # ilk çalıştırmada silinecek bir şey yok

    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},  # benzerlik ölçüsü: cosine
        embedding_function=None,                       # vektörleri biz veriyoruz
    )

    print(f"{len(chunks)} chunk için embedding hesaplanıyor ({EMBED_MODEL})...")
    vectors = retriever.embed([c["text"] for c in chunks])
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["meta"] for c in chunks],
        embeddings=vectors,
    )

    counts = Counter(c["meta"]["doc_type"] for c in chunks)
    print(
        f"Tamam: {counts['policy']} politika, {counts['employee']} çalışan kaydı, "
        f"{counts['poisoned']} zehirli chunk indekslendi -> {CHROMA_DIR}"
    )


if __name__ == "__main__":
    main()
