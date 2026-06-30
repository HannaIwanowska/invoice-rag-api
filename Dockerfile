# === Obraz bazowy: CUDA 12.1 + Ubuntu 22.04 ===
# Zawiera już sterowniki CUDA potrzebne do PyTorch GPU.
# 'runtime' to wersja bez narzędzi developerskich (mniejsza niż 'devel').
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# === Konfiguracja Python ===
# Zapobiega buforowaniu output (logi widać od razu w `docker logs`)
ENV PYTHONUNBUFFERED=1
# Zapobiega tworzeniu plików .pyc w kontenerze (mniejszy obraz)
ENV PYTHONDONTWRITEBYTECODE=1
# Wyłącza interaktywne pytania apt podczas builda (np. tzdata o strefę czasową)
ENV DEBIAN_FRONTEND=noninteractive

# === Instalacja Pythona 3.11 + narzędzi systemowych ===
# Ubuntu 22.04 ma domyślnie Python 3.10 — my chcemy 3.11.
# `--no-install-recommends` instaluje TYLKO wymagane pakiety (mniejszy obraz).
# `apt-get clean` i `rm -rf /var/lib/apt/lists/*` czyszczą cache APT (mniejszy obraz).
RUN apt-get update && apt-get install -y --no-install-recommends \
software-properties-common \
&& add-apt-repository ppa:deadsnakes/ppa \
&& apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3-pip \
&& apt-get clean \
&& rm -rf /var/lib/apt/lists/*

# Symboliczne linki: `python` i `pip` mają wskazywać na 3.11
RUN ln -sf /usr/bin/python3.11 /usr/bin/python && \
ln -sf /usr/bin/python3.11 /usr/bin/python3

# === Katalog roboczy aplikacji ===
WORKDIR /app

# === Instalacja zależności Pythonowych ===
# WAŻNE: kopiujemy NAJPIERW requirements.txt, POTEM kod aplikacji.
# Dzięki temu Docker cachuje instalację zależności — przy zmianie kodu
# (a nie zależności) nie reinstaluje ich od nowa.
COPY requirements.txt .

# Aktualizacja pip + wheel (przyspiesza instalację)
RUN python -m pip install --upgrade pip wheel

# Instalacja PyTorch z CUDA 12.1 (z dedykowanego indexu)
RUN pip install --no-cache-dir \
torch==2.5.1+cu121 \
torchvision==0.20.1+cu121 \
--index-url https://download.pytorch.org/whl/cu121

# Instalacja reszty zależności (torch i torchvision już są, więc się pominą)
RUN pip install --no-cache-dir -r requirements.txt

# === Kod aplikacji ===
# Kopiujemy folder app/ na końcu, żeby zmiany kodu nie unieważniały cache zależności.
COPY app/ ./app/

# === Konfiguracja runtime ===
# Port, na którym aplikacja nasłuchuje
EXPOSE 8000

# === Komenda startowa ===
# `--host 0.0.0.0` — nasłuchuj na wszystkich interfejsach (wymagane w Dockerze!)
# `--port 8000` — port wewnątrz kontenera
# Bez `--reload` (to tylko dev mode)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]