import re
from time import time

import torch
from PIL import Image
from transformers import DonutProcessor, VisionEncoderDecoderModel

from app.storage import store
from app.schemas import DocumentStatus
from app.chunking import build_chunks
from app.vectorstore import index_document


# === Konfiguracja modelu ===
MODEL_NAME = "katanaml-org/invoices-donut-model-v1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TASK_PROMPT = "<s_cord-v2>"


# Lazy loading — zmienne globalne, na razie None
_processor = None
_model = None


def _load_model():
    """Ładuje Donut'a przy pierwszym wywołaniu, potem zwraca z cache."""
    global _processor, _model
    if _model is None:
        print(f"[processor] Ładuję Donut'a na {DEVICE}...")
        _processor = DonutProcessor.from_pretrained(MODEL_NAME)
        _model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME, use_safetensors=True)
        _model.to(DEVICE)
        _model.eval()
        print("[processor] Donut gotowy.")
    return _processor, _model


def run_donut(image_path: str) -> dict:
    """Uruchamia OCR Donut'a na podanym obrazku, zwraca wyciągnięte dane jako dict."""
    processor, model = _load_model()

    image = Image.open(image_path).convert("RGB")
    pixel_values = processor(image, return_tensors="pt").pixel_values.to(DEVICE)

    decoder_input_ids = processor.tokenizer(
        TASK_PROMPT, add_special_tokens=False, return_tensors="pt"
    ).input_ids.to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            pixel_values,
            decoder_input_ids=decoder_input_ids,
            max_length=model.decoder.config.max_position_embeddings,
            pad_token_id=processor.tokenizer.pad_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
            use_cache=True,
            num_beams=1,
            bad_words_ids=[[processor.tokenizer.unk_token_id]],
            return_dict_in_generate=True,
        )

    sequence = processor.batch_decode(outputs.sequences)[0]
    sequence = sequence.replace(processor.tokenizer.eos_token, "").replace(processor.tokenizer.pad_token, "")
    sequence = re.sub(r"<.*?>", "", sequence, count=1).strip()

    return processor.token2json(sequence)


def process_document(document_id: str) -> None:
    """Przetwarza dokument w tle: status → processing → completed (lub failed)."""
    doc = store.get(document_id)
    if doc is None:
        return

    # time.sleep(20)  
    
    try:
        store.update(document_id, status=DocumentStatus.processing)

        # OCR
        structured = run_donut(doc["filepath"])
        
        # Chunking
        chunks = build_chunks(document_id, structured, doc["filename"])

        # Płaski tekst dokumentu (sklejone chunki)
        text = "\n".join(c["text"] for c in chunks)
    
        # Indeksowanie do ChromaDB
        index_document(document_id, chunks)

        # Aktualizacja statusu i zapis wyników
        store.update(
            document_id,
            status=DocumentStatus.completed,
            structured_data=structured,
            chunks=chunks,
            text=text,
            indexed=True,                  
        )

    except Exception as e:
        store.update(
            document_id,
            status=DocumentStatus.failed,
            error=str(e),
        )