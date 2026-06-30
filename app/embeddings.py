from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

# === Konfiguracja ===
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536  # wymiarowość wektorów dla tego modelu

# Lazy loading klienta — singleton
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """Zwraca klienta OpenAI, tworzy go przy pierwszym wywołaniu."""
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generuje embeddingi dla listy tekstów (batch)."""
    if not texts:
        return []

    client = _get_client()
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]


def embed_query(text: str) -> list[float]:
    """Generuje embedding pojedynczego tekstu (np. pytania)."""
    return embed_texts([text])[0]