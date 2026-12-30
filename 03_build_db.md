# 03_build_db.py

Πρόγραμμα του Σταδίου 3 που μετατρέπει τα chunks του `chunks.json` σε διανυσματικές αναπαραστάσεις (embeddings) μέσω του `gemini-embedding-001` και τα αποθηκεύει μόνιμα στην τοπική διανυσματική βάση `ChromaDB` (`chroma_db/`).

## Σύνοψη

| Χαρακτηριστικό | Τιμή |
| --- | --- |
| Στάδιο | 3 — Embeddings και αποθήκευση στη ChromaDB |
| Είσοδος | `chunks.json`, `.env` (`GEMINI_API_KEY`) |
| Έξοδος | `chroma_db/` (συλλογή `rag_documents`, χώρος `cosine`) |
| Μοντέλο Embeddings | `gemini-embedding-001` (`task_type="RETRIEVAL_DOCUMENT"`) |
| Ομαδοποίηση | `BATCH_SIZE = 20` |
| Εξαρτήσεις | `chromadb`, `google-genai`, `python-dotenv` |

## Εκτέλεση

```powershell
python 03_build_db.py
```

## Σταθερές ρυθμίσεων

| Σταθερά | Προεπιλογή | Ρόλος |
| --- | --- | --- |
| `CHUNKS_FILE` | `Path("chunks.json")` | Αρχείο chunks από το Στάδιο 2 |
| `CHROMA_DIR` | `Path("chroma_db")` | Φάκελος μόνιμης αποθήκευσης ChromaDB |
| `COLLECTION_NAME` | `"rag_documents"` | Όνομα συλλογής στη ChromaDB |
| `EMBEDDING_MODEL` | `"gemini-embedding-001"` | Μοντέλο παραγωγής διανυσμάτων (3072 διαστάσεις) |
| `BATCH_SIZE` | `20` | Πλήθος chunks ανά κλήση embedding |

## Συναρτήσεις

- `sanitize_metadata(meta)`: Φιλτράρει και μετατρέπει τα metadata ώστε να περιέχουν μόνο τύπους αποδεκτούς από τη ChromaDB (`str`, `int`, `float`, `bool`).
- `embed_batch_with_retry(client, texts, max_retries=5, base_delay=2.0)`: Υπολογίζει embeddings για ένα πακέτο κειμένων με `task_type="RETRIEVAL_DOCUMENT"` και exponential backoff + jitter σε σφάλματα `429`, `500`, `503`, `504`.
- `main()`:
  1. Διαβάζει το `chunks.json` και ελέγχει το `GEMINI_API_KEY`.
  2. Ανοίγει ή δημιουργεί τη συλλογή `rag_documents` με `{"hnsw:space": "cosine"}`.
  3. Εφαρμόζει checkpointing: παραλείπει όσα `id` υπάρχουν ήδη στη βάση.
  4. Υπολογίζει embeddings ανά πακέτο των 20 και αποθηκεύει αμέσως κάθε πακέτο με `collection.upsert(...)` και παύση `0.5s`.
  5. Εμφανίζει σύνοψη (πλήθος εγγραφών, διάσταση διανύσματος, δείγμα πρώτων 6 τιμών και metadata).

## Ιδιαιτερότητα: Checkpointing

Αν η εκτέλεση διακοπεί λόγω προσωρινού σφάλματος δικτύου ή API, η επανεκτέλεση του `python 03_build_db.py` συνεχίζει μόνο από τα chunks που δεν έχουν αποθηκευτεί ακόμη, αποφεύγοντας διπλές κλήσεις στο API.
