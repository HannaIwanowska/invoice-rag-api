from app.embeddings import _get_client
from app.vectorstore import search


# === Konfiguracja ===
LLM_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """Jesteś asystentem analitycznym pomagającym użytkownikom \
rozumieć zawartość ich faktur. Odpowiadasz wyłącznie na podstawie \
podanych fragmentów faktur ("kontekst"). 

Zasady:
1. Odpowiadaj zwięźle i konkretnie, po polsku.
2. Jeśli kontekst nie zawiera odpowiedzi, powiedz: \
"Nie znalazłem tej informacji w dostępnych fakturach."
3. Gdy podajesz konkretne dane (kwoty, numery faktur), odwołuj się \
do numeru faktury (np. "Faktura 76999802").
4. Nie wymyślaj danych, których nie ma w kontekście.
"""


def build_prompt(question: str, search_results: list[dict]) -> str:
    """Składa user prompt z pytaniem + kontekstem z chunków."""
    if not search_results:
        return f"Pytanie: {question}\n\nKontekst: (brak dokumentów w bazie)"

    context_parts = []
    for i, r in enumerate(search_results, start=1):
        context_parts.append(f"[Fragment {i}]\n{r['text']}")
    context = "\n\n".join(context_parts)

    return f"Kontekst (fragmenty faktur):\n\n{context}\n\nPytanie: {question}"


def call_llm(user_prompt: str) -> str:
    """Wywołuje OpenAI Chat API i zwraca tekst odpowiedzi."""
    client = _get_client()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )
    return response.choices[0].message.content.strip()


def answer_question(question: str, top_k: int = 5) -> dict:
    """
    Główna funkcja RAG: search → prompt → LLM → odpowiedź.

    Zwraca słownik: {answer, sources}
    """
    # 1. Wyszukaj relewantne chunki
    results = search(question, top_k=top_k)

    # 2. Zbuduj prompt
    prompt = build_prompt(question, results)

    # 3. Wywołaj LLM
    answer = call_llm(prompt)

    # 4. Zwróć odpowiedź + źródła (chunki)
    return {
        "answer": answer,
        "sources": results,
    }