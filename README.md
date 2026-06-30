# OCR/VLM RAG API

REST API do odczytu dokumentów (faktur, paragonów, formularzy) za pomocą modelu vision-language oraz wyszukiwania informacji w odczytanych treściach z wykorzystaniem podejścia RAG (Retrieval-Augmented Generation).

Aplikacja realizuje pełen pipeline:
obraz dokumentu → OCR/VLM (Donut) → tekst + JSON → embedding → baza wektorowa → wyszukiwanie / odpowiedź RAG

## Spis treści

1. [Architektura](#architektura)
2. [Struktura projektu](#struktura-projektu)
3. [Wymagania](#wymagania)
4. [Instalacja lokalna](#instalacja-lokalna)
5. [Uruchomienie w Dockerze](#uruchomienie-w-dockerze)
6. [Endpointy API](#endpointy-api)
7. [Docker — wyjaśnienia](#docker--wyjaśnienia)
8. [Decyzje projektowe](#decyzje-projektowe)
9. [Znane ograniczenia](#znane-ograniczenia)

---

## Architektura

System składa się z następujących komponentów:

| Komponent | Technologia | Rola |
|---|---|---|
| **REST API** | FastAPI + Pydantic | Endpointy HTTP, walidacja danych |
| **OCR/VLM** | Donut (`katanaml-org/invoices-donut-model-v1`) | Odczyt obrazu → JSON ze strukturą faktury |
| **Chunking** | Custom (`app/chunking.py`) | Podział JSON-a faktury na semantyczne fragmenty (header, items, summary) |
| **Embeddingi** | OpenAI `text-embedding-3-small` | Wektoryzacja chunków do bazy wektorowej |
| **Baza wektorowa** | ChromaDB (persystentna, lokalny dysk) | Magazyn embeddingów + wyszukiwanie semantyczne |
| **LLM (RAG)** | OpenAI `gpt-4o-mini` | Generowanie odpowiedzi na podstawie kontekstu |
| **Storage dokumentów** | JSON (`data/documents.json`) | Metadane dokumentów + statusy przetwarzania |

### Flow przetwarzania dokumentu

```
1. Klient wysyła obraz faktury → POST /documents/upload
2. API zapisuje plik na dysku, tworzy wpis ze statusem "queued"
3. BackgroundTasks uruchamia OCR w tle:
- status: queued → processing
- Donut odczytuje obraz, zwraca JSON ze strukturą
- Chunking dzieli JSON na fragmenty (1 header + N items + 1 summary)
- Każdy chunk dostaje embedding i ląduje w ChromaDB
- status: processing → completed
4. Klient odpytuje GET /documents/{id} aż dostanie status: completed
5. Klient może zadawać pytania przez POST /rag/answer
```

---

## Struktura projektu

```
Projekt/
│
├── app/                          # Kod aplikacji
│   ├── __init__.py
│   ├── main.py                   # FastAPI app + endpointy
│   ├── schemas.py                # Modele Pydantic (request/response)
│   ├── storage.py                # Persystentny store dokumentów (JSON)
│   ├── processor.py              # Background task: OCR + chunking + indeksowanie
│   ├── chunking.py               # Logika podziału JSON-a faktury na chunki
│   ├── embeddings.py             # Wrapper do OpenAI embeddings
│   ├── vectorstore.py            # Wrapper do ChromaDB
│   └── llm.py                    # Wrapper do OpenAI chat completions
│
├── data/                         # Dane runtime (NIE w obrazie Docker)
│   ├── uploads/                  # Wgrane obrazy
│   ├── documents.json            # Stan dokumentów
│   └── chroma/                   # Baza wektorowa ChromaDB
│
├── Dockerfile                    # Definicja obrazu Docker
├── .dockerignore                 # Pliki ignorowane przy buildzie
├── .env                          # Klucze API (NIE wrzucane do obrazu!)
├── requirements.txt              # Zależności Pythonowe
└── README.md                     # Ten plik
```
---

## Wymagania

### Sprzęt

- **Procesor:** dowolny x86_64 (Intel/AMD)
- **RAM:** min. 8 GB (rekomendowane 16 GB)
- **GPU (opcjonalne, ale rekomendowane):** NVIDIA z CUDA 12.1+ — przyspiesza OCR ~10x
- **Dysk:** ~15 GB wolnego miejsca (obraz Docker ~13 GB + modele Donut ~800 MB)

### Oprogramowanie

#### Do uruchomienia w Dockerze (rekomendowane)

- **Docker Desktop** 27+ (Windows/Mac/Linux)
- **NVIDIA Container Toolkit** (jeśli używasz GPU; na Windows wbudowane w Docker Desktop + WSL2)

#### Do uruchomienia lokalnego (dev mode)

- **Python 3.11+**
- **uv** lub **pip** do zarządzania pakietami
- (opcjonalnie) **CUDA 12.1+** + odpowiednia wersja PyTorch

### Klucz API

Aplikacja wymaga klucza **OpenAI API** (`OPENAI_API_KEY`).
Można uzyskać na: https://platform.openai.com/api-keys

Klucz należy umieścić w pliku `.env` w głównym folderze projektu:

```env
OPENAI_API_KEY=sk-proj-...
```

---

## Instalacja lokalna

> 💡 Sekcja opcjonalna — dla developerów chcących uruchomić aplikację bez Dockera.  
> **Rekomendowana ścieżka to Docker** (sekcja niżej).

### 1. Klonowanie/rozpakowanie projektu

Rozpakuj plik ZIP do wybranego folderu, np. `C:\Projekty\OCR-RAG-API\`.

### 2. Utworzenie środowiska wirtualnego

Z poziomu folderu projektu:

```powershell
# Z użyciem uv (rekomendowane, szybsze)
uv venv
.venv\Scripts\activate

# LUB klasycznie z pip
python -m venv .venv
.venv\Scripts\activate
```

### 3. Instalacja zależności

```powershell
# Z użyciem uv
uv pip install -r requirements.txt

# LUB z pip
pip install -r requirements.txt
```

> ⚠️ **PyTorch z CUDA**: jeśli masz GPU NVIDIA i chcesz przyspieszyć OCR, zainstaluj PyTorch z indeksu CUDA:
> ```powershell
> pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
> ```

### 4. Konfiguracja klucza API

Utwórz plik `.env` w głównym folderze:

```env
OPENAI_API_KEY=sk-proj-...
```

### 5. Uruchomienie serwera deweloperskiego

```powershell
uvicorn app.main:app --reload
```

Aplikacja będzie dostępna pod: **http://localhost:8000/docs**

---

## Uruchomienie w Dockerze

To jest **rekomendowany sposób** uruchomienia projektu — zapewnia identyczne środowisko niezależnie od systemu operacyjnego.

### 1. Build obrazu

Z poziomu głównego folderu projektu (tam gdzie znajduje się `Dockerfile`):

```powershell
docker build -t ocr-rag-api .
```

> ⏱️ **Pierwszy build** trwa **10-15 minut** (pobranie obrazu CUDA ~2 GB, instalacja PyTorch ~3 GB, pozostałe zależności).  
> **Kolejne buildy** (po zmianach w kodzie) trwają **kilkanaście sekund** dzięki mechanizmowi warstw cache (szczegóły w sekcji [Docker — wyjaśnienia](#docker--wyjaśnienia)).

Po zakończeniu możesz sprawdzić:

```powershell
docker images
```

Powinieneś zobaczyć wpis `ocr-rag-api:latest` (~13 GB).

### 2. Uruchomienie kontenera

#### Wariant A — z GPU (rekomendowany)

```powershell
docker run --gpus all -p 8000:8000 --env-file .env -v ${PWD}/data:/app/data --name ocr-rag-container ocr-rag-api
```

#### Wariant B — bez GPU (CPU-only fallback)

Jeżeli host **nie ma karty NVIDIA** lub `--gpus all` nie działa:

```powershell
docker run -p 8000:8000 --env-file .env -v ${PWD}/data:/app/data --name ocr-rag-container ocr-rag-api
```

> ⚠️ **Bez GPU**: OCR pojedynczej faktury trwa **~30-60 sekund** (zamiast ~5s na GPU). Funkcjonalnie wszystko działa.

### Wyjaśnienie flag

| Flaga | Znaczenie |
|---|---|
| `--gpus all` | Udostępnia kontenerowi wszystkie GPU hosta (wymaga NVIDIA Container Toolkit) |
| `-p 8000:8000` | Mapuje port hosta 8000 → port kontenera 8000 |
| `--env-file .env` | Wczytuje zmienne środowiskowe z `.env` (m.in. `OPENAI_API_KEY`). **Klucz NIE jest wbudowywany w obraz** — jest przekazywany dopiero przy uruchomieniu. |
| `-v ${PWD}/data:/app/data` | Montuje folder `data/` z hosta do kontenera. Dzięki temu uploadowane faktury i baza wektorowa **przeżywają** restart kontenera. |
| `--name ocr-rag-container` | Nadaje kontenerowi czytelną nazwę (ułatwia zarządzanie) |
| `ocr-rag-api` | Nazwa obrazu, który ma być uruchomiony |

### 3. Sprawdzenie działania

Po uruchomieniu w logach powinno pojawić się:

```
INFO:     Started server process [1]
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

Otwórz w przeglądarce: **http://localhost:8000/docs**

Powinieneś zobaczyć interfejs Swagger UI ze wszystkimi 6 endpointami.

### 4. Zarządzanie kontenerem

```powershell
# Zatrzymanie kontenera (zachowuje dane w /data)
docker stop ocr-rag-container

# Ponowne uruchomienie (po stop)
docker start ocr-rag-container

# Podgląd logów na żywo
docker logs -f ocr-rag-container

# Usunięcie kontenera (po stop)
docker rm ocr-rag-container

# Usunięcie obrazu (po rm)
docker rmi ocr-rag-api
```

---

## Endpointy API

Pełna interaktywna dokumentacja dostępna jest pod **http://localhost:8000/docs** (Swagger UI).

### `GET /health`

Sprawdzenie stanu aplikacji.

**Response (200 OK):**
```json
{"status": "ok"}
```

### `POST /documents/upload`

Upload obrazu dokumentu. Akceptuje pliki `.jpg`, `.jpeg`, `.png`.

**Request:** `multipart/form-data` z polem `file`

**Response (202 Accepted):**
```json
{
"document_id": "2b7ce040-a484-4f08-8956-f8343de46fb8",
"status": "queued"
}
```

**Możliwe błędy:**
- `400 Bad Request` — niepoprawny format pliku
- `422 Unprocessable Entity` — brak pliku w request

### `GET /documents/{document_id}`

Pobiera status oraz wynik przetwarzania dokumentu.

**Response (200 OK):**
```json
{
"document_id": "2b7ce040-...",
"filename": "1.jpg",
"status": "completed",
"text": "Faktura nr 40378170, data: 10/15/2012. Sprzedawca: Patel, Thompson...",
"structured_data": {
  "header": { "invoice_no": "40378170", "seller": "...", ... },
  "items": { ... },
  "summary": { "total_gross_worth": "$8.25", ... }
},
"indexed": true,
"error": null,
"created_at": "2026-06-03T15:49:46+00:00",
"updated_at": "2026-06-03T15:57:02+00:00"
}
```

**Możliwe statusy:** `queued`, `processing`, `completed`, `failed`

**Możliwe błędy:**
- `404 Not Found` — dokument o podanym ID nie istnieje

### `POST /documents/{document_id}/index`

Ręczne dodanie dokumentu do indeksu RAG. (Indeksowanie odbywa się automatycznie po OCR — ten endpoint jest pomocniczy, np. do reindeksacji.)

**Response (200 OK):**
```json
{
"document_id": "2b7ce040-...",
"indexed": true,
"chunks_count": 3
}
```

**Możliwe błędy:**
- `404 Not Found` — dokument nie istnieje
- `409 Conflict` — dokument nie został jeszcze przetworzony (status ≠ `completed`)

### `POST /rag/search`

Wyszukiwanie semantyczne fragmentów dokumentów.

**Request:**
```json
{
"query": "Jakie produkty na fakturze?",
"top_k": 3
}
```

**Response (200 OK):**
```json
{
"query": "Jakie produkty na fakturze?",
"results": [
  {
    "text": "Faktura nr 40378170, pozycja 1: Leed's Wine Companion...",
    "metadata": {
      "document_id": "50509b41-...",
      "filename": "1.jpg",
      "invoice_no": "40378170",
      "chunk_type": "item"
    },
    "distance": 0.94
  }
]
}
```

### `POST /rag/answer`

Zadawanie pytań do dokumentów. Wykorzystuje RAG: wyszukuje pasujące chunki + generuje odpowiedź przez LLM.

**Request:**
```json
{
"question": "Kto jest sprzedawcą?",
"top_k": 3
}
```

**Response (200 OK):**
```json
{
"question": "Kto jest sprzedawcą?",
"answer": "Sprzedawcą jest Patel, Thompson and Montgomery.",
"sources": [
  {
    "text": "Faktura nr 40378170, ... Sprzedawca: Patel, Thompson and Montgomery...",
    "metadata": { "document_id": "50509b41-...", "filename": "1.jpg" },
    "distance": 1.05
  }
]
}
```

### Przykłady pytań

**Dla faktur:**
- *"Kto jest sprzedawcą?"*
- *"Jaki jest numer faktury?"*
- *"Jaka jest kwota netto / brutto?"*
- *"Jaka jest stawka VAT?"*
- *"Które dokumenty zawierają produkty z kategorii X?"*

---

## Docker — wyjaśnienia

Ta sekcja wyjaśnia kluczowe pojęcia związane z konteneryzacją aplikacji. 

### Czym jest Dockerfile

**Dockerfile** to plik tekstowy zawierający **instrukcje budowy obrazu Docker** — można go porównać do "przepisu kulinarnego" lub skryptu instalacyjnego.

Każda linia w Dockerfile to **jedna instrukcja**, która zostaje wykonana podczas budowania obrazu (np. instalacja pakietu, skopiowanie pliku, ustawienie zmiennej środowiskowej).

**Przykład z naszego projektu:**

```dockerfile
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04   # obraz bazowy
WORKDIR /app                                    # katalog roboczy
COPY requirements.txt .                         # kopiowanie pliku
RUN pip install -r requirements.txt             # wykonanie komendy
COPY app/ ./app/                                # kopiowanie kodu
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Najważniejsze instrukcje:**

| Instrukcja | Znaczenie |
|---|---|
| `FROM` | Określa obraz bazowy, na którym budujemy nasz |
| `RUN` | Wykonuje komendę **podczas budowy** (np. instalacja pakietu) |
| `COPY` | Kopiuje pliki z hosta do obrazu |
| `WORKDIR` | Ustawia katalog roboczy dla kolejnych instrukcji |
| `ENV` | Ustawia zmienną środowiskową |
| `EXPOSE` | Deklaracja portu, na którym aplikacja nasłuchuje |
| `CMD` | Komenda wykonywana **przy starcie kontenera** (nie podczas builda!) |

### Czym jest .dockerignore

`.dockerignore` to plik analogiczny do `.gitignore`, ale działający **w kontekście budowy obrazu Docker**.

Określa, **które pliki i foldery z bieżącego katalogu mają zostać pominięte** przy budowaniu obrazu.

**Po co to robić?**

1. **Wydajność** — mniejszy build context = szybszy build. Bez `.dockerignore` Docker przesyła **cały folder projektu** do silnika Docker (włącznie z `.venv/`, który ma 7 GB!).

2. **Bezpieczeństwo** — pliki wrażliwe (`.env` z kluczami API) **NIE trafiają** do obrazu. Gdyby trafiły, każdy kto otrzymałby obraz, miałby dostęp do kluczy.

3. **Reprodukowalność** — pliki użytkownika (`data/uploads/`, `data/chroma/`) nie zaśmiecają obrazu. Każdy build daje "czysty" obraz.

4. **Czytelność cache** — zmiany w plikach ignorowanych nie unieważniają cache warstw Docker.

**Przykład z naszego projektu:**

```
.venv/              # środowisko wirtualne (7 GB!)
__pycache__/        # cache bytecode Pythona
.git/               # historia repo
.env                # KLUCZE API — krytyczne!
data/uploads/       # uploadowane przez użytkowników obrazy
data/chroma/        # baza wektorowa (lokalna)
test_*.py           # skrypty testowe
README.md           # niepotrzebny w runtime
```

### Czym jest docker context

**Build context** to **zbiór plików**, które Docker udostępnia podczas budowania obrazu. Określa się go w komendzie `docker build`:

```powershell
docker build -t ocr-rag-api .
                        ↑
                        tu jest build context (kropka = bieżący folder)
```

Co dokładnie się dzieje:

1. Docker **pakuje** wszystkie pliki z bieżącego folderu (z pominięciem tych z `.dockerignore`).
2. **Wysyła** je do silnika Docker (lokalnego lub zdalnego).
3. Silnik **wykonuje** instrukcje z Dockerfile, mając dostęp tylko do plików z context'u.

**Kluczowa konsekwencja:** instrukcja `COPY requirements.txt .` zadziała tylko jeśli `requirements.txt` jest **w build context'cie**. Plik spoza folderu (np. `../shared/lib.py`) **nie jest dostępny**.

> 💡 W zaawansowanych zastosowaniach build context może być **zdalnym repozytorium Git** lub **archiwum**, ale w moim projekcie używam klasycznego "lokalny folder".

### Jak działają warstwy obrazu

Obraz Docker składa się z **warstw (layers)** — każda instrukcja w Dockerfile tworzy **jedną warstwę**.

**Przykład:**

```dockerfile
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04   # warstwa 1: obraz bazowy
RUN apt-get install -y python3.11             # warstwa 2: Python
COPY requirements.txt .                        # warstwa 3: requirements
RUN pip install -r requirements.txt            # warstwa 4: zależności
COPY app/ ./app/                               # warstwa 5: kod aplikacji
```

**Co istotne:**

1. **Warstwy są tylko-do-odczytu** (immutable). Po zbudowaniu nie można ich modyfikować.
2. **Warstwy są współdzielone między obrazami** — jeśli mamy 10 obrazów bazujących na `python:3.11`, warstwa Pythona jest na dysku **raz**.
3. **Warstwy są cache'owane**. Jeśli instrukcja i jej zależności się nie zmieniły, Docker **używa cache** zamiast wykonywać ją ponownie. **To kluczowa optymalizacja!**

**Praktyczny przykład cache:**

W moim projekcie, gdy zmieniam plik `app/main.py` i wykonuję `docker build` ponownie:

| Warstwa | Status |
|---|---|
| 1. CUDA base | ✅ z cache (nic się nie zmieniło) |
| 2. Python install | ✅ z cache |
| 3. `COPY requirements.txt` | ✅ z cache (plik się nie zmienił) |
| 4. `pip install` | ✅ z cache (powyższe się nie zmieniło!) |
| 5. `COPY app/` | ❌ rebuild (zmienił się `main.py`) |

**Czas: ~5 sekund zamiast 11 minut.** To jest moc warstw.

### Optymalizacja czasu builda

Kluczowe techniki:

#### 1. Kolejność instrukcji (od rzadko do często zmiennych)

Pliki, które rzadko się zmieniają, kopiuj **wcześniej**. Pliki często modyfikowane — **na końcu**. (Szczegóły w następnej sekcji.)

#### 2. Minimalizacja liczby warstw

Łącz powiązane komendy w jedno `RUN`:

```dockerfile
# ŹLE — 3 warstwy
RUN apt-get update
RUN apt-get install -y python3.11
RUN apt-get clean

# DOBRZE — 1 warstwa
RUN apt-get update && \
apt-get install -y python3.11 && \
apt-get clean && \
rm -rf /var/lib/apt/lists/*
```

#### 3. Czyszczenie cache pakietów w tej samej warstwie

```dockerfile
RUN apt-get install -y python3.11 \
&& rm -rf /var/lib/apt/lists/*    # czyszczenie w tej samej warstwie!
```

> ⚠️ **Pułapka:** czyszczenie w **osobnej** warstwie nie zmniejsza obrazu! Bo poprzednia warstwa **już zawiera** śmieci. Trzeba czyścić **w tej samej warstwie RUN**.

#### 4. Używanie `--no-install-recommends` w apt

```dockerfile
RUN apt-get install -y --no-install-recommends python3.11
```

Pomija opcjonalne (rekomendowane) pakiety, oszczędzając ~100-300 MB.

#### 5. Używanie `--no-cache-dir` w pip

```dockerfile
RUN pip install --no-cache-dir -r requirements.txt
```

`pip` domyślnie zapisuje pobrane pakiety w cache (~/.cache/pip). W kontenerze ten cache jest niepotrzebny — `--no-cache-dir` go pomija.

#### 6. Użycie `.dockerignore`

(Patrz sekcja wyżej.) Mniejszy build context = szybszy transfer do silnika Docker.

#### 7. Multi-stage builds (zaawansowane)

W bardziej złożonych projektach można użyć kilku obrazów bazowych — np. duży obraz do *kompilacji*, mały do *uruchomienia*. W moim projekcie nie używam tej techniki, bo aplikacja jest interpretowana (Python).

### Dlaczego kolejność instrukcji ma znaczenie

To jest **najważniejsza optymalizacja** Dockerfile, wynikająca z mechanizmu cache warstw.

**Zasada:** *"Co się rzadko zmienia → na górę. Co się często zmienia → na dół."*

#### Dlaczego?

Gdy Docker budujesz obraz, **przy każdej zmianie pliku** unieważnia się cache **tej warstwy ORAZ wszystkich kolejnych**. Czyli zmiana w warstwie 3 powoduje rebuild warstw 3, 4, 5, 6...

#### Przykład — DOBRZE 

```dockerfile
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04
RUN apt-get install ...
WORKDIR /app
COPY requirements.txt .              # ← rzadko się zmienia
RUN pip install -r requirements.txt  # ← BARDZO drogie (10 min)
COPY app/ ./app/                     # ← często się zmienia
CMD ["uvicorn", ...]
```

**Co się stanie przy zmianie kodu w `app/main.py`?**

- Warstwy 1-5 (CUDA, apt, WORKDIR, requirements, pip install) → **cache** ✅
- Warstwa 6 (`COPY app/`) → rebuild
- Warstwa 7 (CMD) → rebuild

**Czas: ~10 sekund.**

#### Przykład — ŹLE (przeciwny porządek)

```dockerfile
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04
RUN apt-get install ...
WORKDIR /app
COPY app/ ./app/                     # ← na górze!
COPY requirements.txt .
RUN pip install -r requirements.txt
CMD ["uvicorn", ...]
```

**Co się stanie przy zmianie kodu w `app/main.py`?**

- Warstwy 1-3 → cache ✅
- Warstwa 4 (`COPY app/`) → **rebuild** (zmienił się kod)
- Warstwy 5-7 → **rebuild** (cache unieważniony!)
- W tym `pip install` → **10 minut** za każdą zmianą kodu! 😱

**Czas: ~10 minut zamiast 10 sekund.**

#### Wniosek

W naszym Dockerfile **świadomie** kopiujemy `requirements.txt` **PRZED** kodem aplikacji:

```dockerfile
# Najpierw zależności (rzadko się zmieniają)
COPY requirements.txt .
RUN pip install -r requirements.txt

# Potem kod (często się zmienia)
COPY app/ ./app/
```

Dzięki temu **zmiana kodu nie wymaga reinstalacji 4 GB pakietów**. To **standardowa praktyka** dla projektów Pythonowych w Dockerze.

---

## Decyzje projektowe

Sekcja opisuje **świadome wybory** podjęte podczas projektowania aplikacji oraz ich uzasadnienie.

### 1. Wybór modelu OCR: Donut zamiast Tesseract/PaddleOCR

**Decyzja:** użycie modelu `katanaml-org/invoices-donut-model-v1` (architektura Donut).

**Uzasadnienie:**
- Donut to **end-to-end Document Understanding Transformer** — odczytuje obraz **bezpośrednio do struktury JSON**, bez etapu klasycznego OCR.
- Model jest **dostrojony konkretnie na fakturach** (przez ten sam zespół, który dostarczył dataset).
- Klasyczny OCR (Tesseract) zwraca tylko surowy tekst, który trzeba dopiero parsować — tu mamy gotową strukturę.
- Wymaga GPU dla rozsądnej wydajności, ale dla projektu zaliczeniowego **trade-off jakości jest akceptowalny**.

### 2. Chunking semantyczny zamiast chunking po znakach

**Decyzja:** podział JSON-a faktury na **3 typy chunków**: `header`, `item`, `summary`.

**Uzasadnienie:**
- Klasyczny chunking (np. po 500 znakach) **rozbija logiczne sekcje** — np. dane sprzedawcy mogą być przecięte w środku.
- Nasz chunking respektuje **strukturę faktury**: każda pozycja, podsumowanie i nagłówek to **osobny chunk**.
- Każdy chunk jest **samowystarczający** semantycznie (np. ma `numer faktury` w treści), co poprawia jakość wyszukiwania.
- Metadane (`chunk_type`, `invoice_no`, `item_index`) pozwalają na ewentualne filtrowanie wyników.

### 3. ChromaDB zamiast FAISS / Pinecone

**Decyzja:** baza wektorowa **ChromaDB w trybie persistent local**.

**Uzasadnienie:**
- **Zero konfiguracji** — działa "out of the box", nie wymaga osobnego serwera.
- **Persistent na dysku** — dane przeżywają restart aplikacji (folder `data/chroma/`).
- **Wbudowane filtrowanie po metadanych** — łatwe rozszerzenie funkcjonalności (np. wyszukiwanie tylko w fakturach > 1000 PLN).
- W przeciwieństwie do FAISS — **automatyczna persystencja**, nie trzeba ręcznie zapisywać/wczytywać indeksu.
- W przeciwieństwie do Pinecone — **lokalne, bez kosztów**, działa offline (poza embeddingami z OpenAI).

### 4. OpenAI dla embeddingów i LLM zamiast modeli lokalnych

**Decyzja:** użycie OpenAI API (`text-embedding-3-small` + `gpt-4o-mini`).

**Uzasadnienie:**
- **Jakość:** modele OpenAI dają bardzo dobre wyniki dla języka polskiego.
- **Wydajność:** lokalne modele (np. `intfloat/multilingual-e5-large`) wymagałyby kolejnych kilku GB RAM/VRAM.
- **Prostota deploymentu:** mniej zależności w obrazie Docker.
- **Trade-off:** koszty API (~$0.0001 za fakturę) i wymóg internetu — akceptowalne dla projektu demo.



---

## Znane ograniczenia

Lista zidentyfikowanych ograniczeń obecnej implementacji oraz potencjalnych ulepszeń.

### 1. Donut ładowany przy każdym wywołaniu

Obecnie funkcja `process_document` wywołuje `_load_model()` przy każdym uploadzie. Model (~800 MB) ładowany jest z dysku za każdym razem, co dodaje ~3-5s opóźnienia.

**Ulepszenie:** lazy singleton — model ładowany **raz** przy pierwszym wywołaniu, potem trzymany w pamięci globalnej.

### 2. Brak obsługi PDF i wielostronicowych dokumentów

Obecnie aplikacja akceptuje tylko `.jpg`, `.jpeg`, `.png`. Dokumenty PDF i wielostronicowe nie są obsługiwane.

**Ulepszenie:** dodać konwersję PDF → seria obrazów (np. przez `pdf2image`) i przetwarzanie każdej strony osobno.

### 3. Brak autentykacji

API jest **publicznie dostępne** — każdy z dostępem do hosta może uploadować dokumenty i odpytywać RAG.

**Ulepszenie:** dodać autentykację OAuth2 / JWT / API Key (FastAPI ma wbudowane wsparcie).

### 4. Storage dokumentów w pliku JSON

Obecnie metadane dokumentów są zapisywane w `data/documents.json` (jeden plik, locking przy zapisie). Przy dużej liczbie dokumentów lub wysokiej współbieżności może to być wąskie gardło.

**Ulepszenie:** migracja do bazy SQL (SQLite / PostgreSQL) z ORM (SQLAlchemy).

### 5. Background tasks bez kolejki / retry

Zadania OCR uruchamiane są w `BackgroundTasks` FastAPI. Przy crashu serwera **w trakcie** przetwarzania — dokument zostaje w stanie `processing` na zawsze.

**Ulepszenie:** Celery + Redis jako broker, z mechanizmem retry przy błędach przejściowych.

### 6. Brak monitoringu / metryk

Aplikacja nie eksportuje metryk Prometheus, brak strukturalnego logowania (JSON logs).

**Ulepszenie:** integracja z `prometheus-fastapi-instrumentator`, logging w formacie JSON (`structlog`).

### 7. Obraz Docker oparty o deprecated CUDA image

Używany obraz bazowy `nvidia/cuda:12.1.0-runtime-ubuntu22.04` jest oznaczony przez NVIDIA jako **deprecated** (zostanie usunięty w przyszłości).

**Ulepszenie:** migracja do nowszej wersji CUDA (12.4+) i Ubuntu 24.04.

---

## Autor

Hanna Iwanowska
Projekt zaliczeniowy z przedmiotu **Wdrażanie AI**, SGGW, 2026.