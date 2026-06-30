from datetime import datetime, timezone
import json
from pathlib import Path


class DocumentStore:
    def __init__(self):
        self._file = Path("data/documents.json")
        self._file.parent.mkdir(parents=True, exist_ok=True)
        self._docs = {}                     
        self._load()

    def _save(self):
        with open(self._file, 'w', encoding='utf-8') as f:
            json.dump(self._docs, f, ensure_ascii=False, indent=2)

    def _load(self):
        if self._file.exists():
            with open(self._file, encoding='utf-8') as f:
                self._docs = json.load(f)

    def create(self, document_id, filename, filepath):
        now = datetime.now(timezone.utc).isoformat()
        doc = {
            "document_id": document_id,
            "filename": filename,
            "filepath": filepath,
            "status": "queued",
            "text": None,
            "structured_data": None,
            "chunks": None,                 # ← NOWE pole
            "error": None,
            "indexed": False,
            "created_at": now,
            "updated_at": now,
        }
        self._docs[document_id] = doc
        self._save()
        return doc

    def get(self, document_id):
        return self._docs.get(document_id)

    def update(self, document_id, **kwargs):
        doc = self.get(document_id)
        if doc is None:
            return None
        for key, value in kwargs.items():
            doc[key] = value
        doc["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._save()
        return doc


store = DocumentStore()   

