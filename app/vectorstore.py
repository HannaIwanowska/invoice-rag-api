import chromadb

from app.embeddings import embed_texts, embed_query


# === Konfiguracja ===
CHROMA_PATH = "data/chroma"
COLLECTION_NAME = "invoices"

# Singleton
_client = None
_collection = None


def _get_collection():
    """Zwraca kolekcję ChromaDB (singleton)."""
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
        _collection = _client.get_or_create_collection(name=COLLECTION_NAME)
    return _collection


def index_document(document_id: str, chunks: list[dict]) -> int:
    """
    Indeksuje wszystkie chunki danego dokumentu w bazie wektorowej.

    Jeśli dokument był już zaindeksowany — najpierw usuwa stare chunki,
    żeby uniknąć duplikatów.

    Zwraca liczbę zaindeksowanych chunków.
    """
    if not chunks:
        return 0

    collection = _get_collection()

    # 1. Usuń stare chunki tego dokumentu (jeśli były)
    collection.delete(where={"document_id": document_id})

    # 2. Wygeneruj embeddingi
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    # 3. Przygotuj ID i metadane
    ids = [f"{document_id}__{i}" for i in range(len(chunks))]
    metadatas = [c["metadata"] for c in chunks]

    # 4. Dodaj do kolekcji
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    return len(chunks)


def search(query_text: str, top_k: int = 5) -> list[dict]:
    """
    Wyszukuje top_k najbardziej podobnych chunków do podanego pytania.

    Zwraca listę słowników: {text, metadata, distance}
    """
    collection = _get_collection()
    query_vector = embed_query(query_text)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
    )

    # Spłaszczamy wyniki (ChromaDB zwraca listy list, bo można pytać o wiele query naraz)
    output = []
    for i in range(len(results["ids"][0])):
        output.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
        })

    return output