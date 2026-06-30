def build_chunks(document_id: str, structured_data: dict, filename: str) -> list[dict]:
    """Zamienia structured_data z Donut'a na listę chunków gotowych do indeksowania."""
    chunks = []

    header = structured_data.get("header", {})
    invoice_no = header.get("invoice_no", "unknown")

    # === Chunk 1: HEADER ===
    header_text = (
        f"Faktura nr {invoice_no}, "
        f"data: {header.get('invoice_date', '')}. "
        f"Sprzedawca: {header.get('seller', '')}. "
        f"NIP sprzedawcy: {header.get('seller_tax_id', '')}. "
        f"Klient: {header.get('client', '')}. "
        f"NIP klienta: {header.get('client_tax_id', '')}. "
        f"IBAN: {header.get('iban', '')}."
    )

    chunks.append({
        "text": header_text,
        "metadata": {
            "document_id": document_id,
            "filename": filename,
            "invoice_no": invoice_no,
            "chunk_type": "header",
        }
    })

    # === Chunk 2: ITEMS ===
    items = structured_data.get("items", [])

    # Normalizacja: Donut czasem zwraca pojedynczy słownik zamiast listy
    if isinstance(items, dict):
        items = [items]

    for idx, item in enumerate(items, start=1):
        item_text = (
            f"Faktura nr {invoice_no}, pozycja {idx}: "
            f"{item.get('item_desc', '')}. "
            f"Ilość: {item.get('item_qty', '')}. "
            f"Cena netto: {item.get('item_net_price', '')}. "
            f"Wartość netto: {item.get('item_net_worth', '')}. "
            f"VAT: {item.get('item_vat', '')}. "
            f"Wartość brutto: {item.get('item_gross_worth', '')}."
        )

        chunks.append({
            "text": item_text,
            "metadata": {
                "document_id": document_id,
                "filename": filename,
                "invoice_no": invoice_no,
                "chunk_type": "item",
                "item_index": idx,
            }
        })

    # === Chunk 3: SUMMARY ===
    summary = structured_data.get("summary", {})

    summary_text = (
        f"Faktura nr {invoice_no}, podsumowanie. "
        f"Wartość netto: {summary.get('total_net_worth', '')}. "
        f"VAT: {summary.get('total_vat', '')}. "
        f"Wartość brutto: {summary.get('total_gross_worth', '')}."
    )

    chunks.append({
        "text": summary_text,
        "metadata": {
            "document_id": document_id,
            "filename": filename,
            "invoice_no": invoice_no,
            "chunk_type": "summary",
        }
    })

    return chunks

# === Mini test (do usunięcia później) ===
if __name__ == "__main__":
    # Test 1: faktura z 1 pozycją (items jako DICT — pułapka!)
    one_item_data = {
        "header": {
            "invoice_no": "40378170",
            "invoice_date": "10/15/2012",
            "seller": "Patel, Thompson and Montgomery",
        },
        "items": {
            "item_desc": "Wine Companion Bottle Corkscrew",
            "item_qty": "1,00",
            "item_gross_worth": "8,25",
        },
        "summary": {
            "total_gross_worth": "$8,25",
        },
    }

    # Test 2: faktura z 6 pozycjami (items jako LIST)
    six_items_data = {
        "header": {"invoice_no": "76999802"},
        "items": [
            {"item_desc": f"Pozycja {i}", "item_gross_worth": f"{i*100}"}
            for i in range(1, 7)
        ],
        "summary": {"total_gross_worth": "$X"},
    }

    print("=== TEST 1: 1 pozycja (dict) ===")
    result1 = build_chunks("test-1", one_item_data, "1.jpg")
    print(f"Liczba chunków: {len(result1)}")
    for c in result1:
        print(f"  - [{c['metadata']['chunk_type']}] {c['text'][:60]}...")

    print("\n=== TEST 2: 6 pozycji (list) ===")
    result2 = build_chunks("test-2", six_items_data, "3.jpg")
    print(f"Liczba chunków: {len(result2)}")
    for c in result2:
        print(f"  - [{c['metadata']['chunk_type']}] {c['text'][:60]}...")