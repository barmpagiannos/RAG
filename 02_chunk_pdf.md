# 02_chunk_pdf.py

Πρόγραμμα του Σταδίου 2 για έξυπνη, δομική ανάγνωση και τεμαχισμό (structure-aware chunking) των αρχείων PDF του φακέλου `documents/`. Διατηρεί τους πίνακες σε μορφή Markdown χωρίς να τους κόβει στη μέση, ξεχωρίζει τις εικόνες/διαγράμματα από τους μαθηματικούς τύπους και υποστηρίζει προαιρετική περιγραφή εικόνων μέσω Gemini API με cache και retry.

## Σύνοψη

| Χαρακτηριστικό | Τιμή |
| --- | --- |
| Στάδιο | 2 — Ανάγνωση, καθαρισμός και τεμαχισμός PDF |
| Είσοδος | `documents/*.pdf` |
| Έξοδος | `chunks.json`, `extracted_images/`, προαιρετικά `image_descriptions_cache.json` |
| Βιβλιοθήκες | `pymupdf4llm`, `python-dotenv`, `google-genai` |
| Παράμετροι | `CHUNK_SIZE = 1000`, `CHUNK_OVERLAP = 150` |
| Μοντέλο εικόνων | `VISION_MODEL = "gemini-4-hydrogen"` |

## Εκτέλεση

Τοπική εκτέλεση χωρίς κλήσεις API (κείμενο, πίνακες Markdown και εξαγωγή εικόνων):

```powershell
python 02_chunk_pdf.py
```

Με πολυτροπική περιγραφή των εξαγόμενων εικόνων/διαγραμμάτων μέσω Gemini API:

```powershell
python 02_chunk_pdf.py --describe-images
```

## Σταθερές ρυθμίσεων

| Σταθερά | Προεπιλογή | Ρόλος |
| --- | --- | --- |
| `DOCUMENTS_DIR` | `Path("documents")` | Φάκελος εισόδου με τα PDF |
| `IMAGES_DIR` | `Path("extracted_images")` | Φάκελος αποθήκευσης εξαγόμενων εικόνων |
| `OUTPUT_CHUNKS_FILE` | `Path("chunks.json")` | Αρχείο εξόδου με τα τεμαχισμένα chunks |
| `IMAGE_CACHE_FILE` | `Path("image_descriptions_cache.json")` | Τοπική cache περιγραφών εικόνων (checkpointing) |
| `CHUNK_SIZE` | `1000` | Στόχος μέγιστου μεγέθους chunk σε χαρακτήρες |
| `CHUNK_OVERLAP` | `150` | Επικάλυψη χαρακτήρων μεταξύ διαδοχικών κειμενικών chunks |
| `VISION_MODEL` | `"gemini-4-hydrogen"` | Μοντέλο Gemini για περιγραφή εικόνων |

## Συναρτήσεις

- `clean_markdown(text)`: Αφαιρεί Markdown links εικόνων (`![](...)`), HTML comments OCR (`Start/End of picture text`), `<br>` και περιττές κενές γραμμές.
- `split_into_semantic_blocks(md_text)`: Διαχωρίζει το κείμενο σελίδας σε λογικά blocks τύπου `heading`, `table` (συνεχόμενες γραμμές που ξεκινούν με `|`) και `paragraph`.
- `split_large_table(table_text, max_chars)`: Αν ένας πίνακας υπερβαίνει το `max_chars`, τον διασπά ανά γραμμές επαναλαμβάνοντας πάντα τις 2 γραμμές κεφαλίδας.
- `build_chunks_from_blocks(blocks, source_name, page_num, initial_section)`: Ομαδοποιεί blocks σε chunks διατηρώντας ακέραιους τους πίνακες, την τρέχουσα ενότητα (`section`) και επικάλυψη στα κειμενικά chunks.
- `extract_picture_files_for_page(page_data, pdf_path, page_num)`: Επιστρέφει μόνο τα PNG αρχεία που αντιστοιχούν σε `class == "picture"` στα `page_boxes` (αγνοώντας inline formulas).
- `call_gemini_with_retry(func, max_retries=5, base_delay=2.0)`: Επαναλαμβάνει κλήσεις API με εκθετική οπισθοχώρηση και τυχαιότητα (exponential backoff + jitter) σε κωδικούς `429`, `500`, `503`, `504`.
- `describe_images_with_gemini(image_records)`: Ελέγχει πρώτα το `image_descriptions_cache.json`. Για νέες εικόνες καλεί το Gemini και αποθηκεύει αμέσως το αποτέλεσμα στην cache.
- `process_pdfs(describe_images=False)`: Ενορχηστρώνει τη φόρτωση όλων των PDF, δημιουργεί τα μοναδικά IDs (`chunk_0001`, ...), γράφει το `chunks.json` και εμφανίζει στατιστική σύνοψη με δείγμα κειμένου και πίνακα.

## Δομή εξόδου (`chunks.json`)

Κάθε στοιχείο της λίστας έχει τη μορφή:

```json
{
  "id": "chunk_0001",
  "text": "...",
  "metadata": {
    "source": "example.pdf",
    "page": 1,
    "section": "Τίτλος ενότητας",
    "content_type": "text | table | image_description",
    "has_table": false
  }
}
```
