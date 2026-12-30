# rag_engine.py

Κεντρικό backend module της εφαρμογής RAG (χωρίς κώδικα διεπαφής χρήστη). Ενσωματώνει τη διαχείριση αρχείων αποκλειστικά μέσα στον φάκελο `documents/`, τον δομικό τεμαχισμό PDF, τον δυναμικό συγχρονισμό της `ChromaDB` (incremental sync), καθώς και έναν προχωρημένο αγωγό ανάκτησης και παραγωγής:

- Hybrid Search (Dense Vector Search + τοπικό Okapi BM25 + συγχώνευση Reciprocal Rank Fusion).
- Query Decomposition (διάσπαση σύνθετων ερωτήσεων και επίλυση follow-up αναφορών).
- Exhaustive Corpus Scan (πλήρης σάρωση όλων των chunks για ερωτήσεις καθολικού ελέγχου όπως «αναφέρεται πουθενά σε όλα τα έγγραφα...»).
- LLM Reranking (βαθμολόγηση υποψηφίων 0-10 πριν την τελική απάντηση).
- Αυτόματο Model Fallback και retry με exponential backoff + jitter.

## Σύνοψη ρυθμίσεων

| Σταθερά | Τιμή | Περιγραφή |
| --- | --- | --- |
| `BASE_DIR` | `Path(__file__).resolve().parent` | Ριζικός φάκελος του project |
| `DOCUMENTS_DIR` | `BASE_DIR / "documents"` | Μοναδικός επιτρεπτός φάκελος εγγράφων |
| `CHROMA_DIR` | `BASE_DIR / "chroma_db"` | Φάκελος μόνιμης βάσης ChromaDB |
| `COLLECTION_NAME` | `"rag_documents"` | Όνομα συλλογής (`hnsw:space = "cosine"`) |
| `SUPPORTED_EXTENSIONS` | `(".pdf",)` | Υποστηριζόμενοι τύποι αρχείων |
| `EMBEDDING_MODEL` | `"gemini-embedding-001"` | Μοντέλο διανυσμάτων (3072 διαστάσεις) |
| `DEFAULT_CHAT_MODEL` | `"gemini-4-hydrogen"` | Προεπιλεγμένο μοντέλο παραγωγής απαντήσεων |
| `FAST_UTILITY_MODEL` | `"gemini-3.5-flash-lite"` | Γρήγορο μοντέλο για ανάλυση ερώτησης και reranking |
| `FALLBACK_MODELS` | `["gemini-4-hydrogen", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]` | Αλυσίδα εφεδρικών μοντέλων |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Μέγεθος και επικάλυψη chunks |
| `BATCH_SIZE` | `20` | Μέγεθος πακέτου embeddings |
| `DEFAULT_TOP_K` | `4` | Προεπιλεγμένο πλήθος τελικών αποσπασμάτων |
| `DEFAULT_MIN_SIMILARITY` | `0.45` | Ελάχιστο κατώφλι cosine similarity |
| `MAX_HISTORY_TURNS` | `4` | Μέγιστοι γύροι ιστορικού στο prompt |
| `RRF_K` | `60` | Σταθερά εξομάλυνσης Reciprocal Rank Fusion |
| `MAX_EXHAUSTIVE_CHUNKS` | `15` | Ανώτατο όριο chunks σε πλήρη σάρωση βάσης |

## 1. Σύνδεση με Gemini API & ChromaDB

- `get_genai_client()`: Φορτώνει το `.env`, ελέγχει το `GEMINI_API_KEY` και επιστρέφει `genai.Client`.
- `get_collection()`: Δημιουργεί (αν λείπει) τον φάκελο `chroma_db/` και επιστρέφει τη συλλογή `rag_documents` με χώρο ομοιότητας `cosine`.
- `get_indexed_sources(collection=None)`: Επιστρέφει ταξινομημένο λεξικό `{source: chunk_count}` για όλα τα ευρετηριασμένα αρχεία.
- `call_with_retry(func, max_retries=4, base_delay=1.5)`: Επαναλαμβάνει κλήσεις API με exponential backoff + jitter σε `429`, `500`, `503`, `504`.

## 2. Ασφαλής διαχείριση αρχείων (`documents/`)

- `_resolve_in_documents(path_or_name)`: Επιβεβαιώνει ότι κάθε διαδρομή επιλύεται αυστηρά μέσα στον φάκελο `documents/` (αποτρέπει path traversal ή πρόσβαση σε άλλους φακέλους όπως το `stuff/`).
- `list_documents()`: Επιστρέφει ταξινομημένη λίστα των `.pdf` αρχείων μέσα στο `documents/`.
- `save_document(filename, data)`: Ελέγχει την επέκταση (`.pdf`) και αποθηκεύει με ασφάλεια το αρχείο στον φάκελο `documents/`.
- `delete_document(filename, collection=None)`: Διαγράφει το αρχείο από το `documents/` και αφαιρεί άμεσα τα αντίστοιχα chunks από τη `ChromaDB`. Επιστρέφει `{"name", "file_deleted", "chunks_removed"}`.

## 3. Ανάγνωση, τεμαχισμός PDF & δυναμικός συγχρονισμός

- `_clean_markdown(text)`, `_split_into_semantic_blocks(md_text)`, `_split_large_table(table_text, max_chars)`, `_build_chunks_from_blocks(...)`: Εσωτερικές βοηθητικές συναρτήσεις δομικού τεμαχισμού που κρατούν ακέραιους τους πίνακες Markdown και διατηρούν το metadata `section`.
- `chunk_pdf_file(pdf_path)`: Διαβάζει ένα PDF μέσω `pymupdf4llm.to_markdown(..., page_chunks=True, header=False, footer=False)` και παράγει chunks με ντετερμινιστικά IDs της μορφής `{filename}::c0001`.
- `_sanitize_metadata(meta)`: Κρατά μόνο τιμές συμβατές με ChromaDB (`str`, `int`, `float`, `bool`).
- `_embed_documents_batch(client, texts)`: Υπολογίζει embeddings πακέτου με `task_type="RETRIEVAL_DOCUMENT"`.
- `sync_database(selected_pdf_paths=None, force_rebuild=False, progress_callback=None)`:
  1. Περιορίζει τις επιλογές αποκλειστικά σε αρχεία μέσα στο `documents/`.
  2. Αν `force_rebuild=True`, καθαρίζει πρώτα όλη τη βάση.
  3. Διαγράφει από τη `ChromaDB` τα chunks όσων αρχείων δεν είναι πλέον επιλεγμένα (`where={"source": src_name}`).
  4. Κάνει chunking και batch embeddings μόνο για τα νέα αρχεία.
  5. Αναφέρει πρόοδο μέσω `progress_callback(message, fraction)` και επιστρέφει `{"added", "removed", "kept", "total_chunks", "sources"}`.

## 4. Hybrid Search, Query Decomposition, Exhaustive Scan & Reranking

- `_normalize_text(text)` και `_tokenize(text)`: Μετατροπή σε πεζά, αφαίρεση ελληνικών τόνων/διακριτικών, ενοποίηση `ς -> σ` και εξαγωγή tokens (`>= 2` χαρακτήρες).
- `_get_corpus_items(collection, source_filter=None)`: Φορτώνει τα κείμενα και metadata της συλλογής (προαιρετικά φιλτραρισμένα ανά αρχείο).
- `_bm25_search(query, corpus_items, top_n, k1=1.5, b=0.75)`: Υλοποιεί τοπική αναζήτηση Okapi BM25 σε `section + text`, με ελαφριά αντιστοίχιση ρίζας (prefix) για ελληνικές και αγγλικές κλίσεις.
- `scan_corpus_for_terms(collection, terms, source_filter=None, max_matches=MAX_EXHAUSTIVE_CHUNKS)`: Πλήρης σάρωση όλων των chunks της βάσης για όρους αναζήτησης (χωρίς το όριο του `top_k`), επιστρέφοντας `total_scanned`, `total_matches`, `matches` και `matching_sources`.
- `_call_json_utility(genai_client, prompt, primary_model=FAST_UTILITY_MODEL)`: Εκτελεί γρήγορες βοηθητικές κλήσεις με `response_mime_type="application/json"` και fallback.
- `analyze_query(genai_client, query, history=None)`: Αναλύει την ερώτηση επιστρέφοντας `sub_queries` (1-4 αυτοτελή υπο-ερωτήματα), `is_exhaustive` (boolean) και `search_terms` (όροι στα ελληνικά και αγγλικά για καθολικό έλεγχο).
- `rerank_chunks(genai_client, query, sub_queries, candidates, top_n)`: Βαθμολογεί υποψήφια αποσπάσματα στην κλίμακα 0-10 μέσω LLM, κρατά όσα έχουν σκορ `>= 3.0` (με fallback αν κανένα δεν περνά το όριο) και επιστρέφει τα `top_n` κορυφαία.
- `retrieve_chunks(...)`: Εκτελεί dense vector search στη `ChromaDB` και, όταν `use_hybrid=True`, συγχωνεύει τα αποτελέσματα με BM25 μέσω Reciprocal Rank Fusion (`1 / (RRF_K + rank)`).

## 5. Σύνθεση Prompt & Εκτέλεση RAG

- `build_augmented_prompt(query, chunks, history=None, exhaustive_info=None)`: Χτίζει το prompt συνδυάζοντας ιστορικό, τυχόν σύνοψη πλήρους σάρωσης βάσης, αποσπάσματα με metadata/scores και την ερώτηση χρήστη.
- `ask_rag(query, history=None, top_k=4, min_similarity=0.45, primary_model="gemini-4-hydrogen", source_filter=None, use_hybrid=True, use_query_decomposition=True, use_reranking=True)`:
  1. Αναλύει/διασπά την ερώτηση (αν `use_query_decomposition=True`).
  2. Εκτελεί Hybrid Retrieval για κάθε sub-query και συγχωνεύει τα αποτελέσματα χωρίς διπλότυπα.
  3. Αν `is_exhaustive=True`, τρέχει `scan_corpus_for_terms(...)` σε όλη τη βάση (και αν δεν υπάρχουν εμφανίσεις επιστρέφει άμεσα τεκμηριωμένη αρνητική απάντηση).
  4. Εφαρμόζει προαιρετικά LLM reranking.
  5. Καλεί το κύριο μοντέλο με `SYSTEM_INSTRUCTION`, `temperature=0.2` και αυτόματο fallback.
  6. Επιστρέφει `{"answer", "model_used", "sources", "retrieval_meta"}`.
